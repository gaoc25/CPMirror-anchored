import os
import csv
import sys
import gzip
import shutil
import xml.etree.ElementTree as ET
import argparse
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from functools import partial

# 限制底层库线程，防止 CPU 抢占
os.environ.update({
    'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
    'VECLIB_MAXIMUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'
})

# 互作类型
INTERACTION_TYPES = [
    'hydrophobic_interactions',
    'hb_mainchain',
    'hb_sidechain',
    'salt_bridges',
    'pi_stacking',
    'cation_pi',
    'metal_complexes',
]

def format_type_ratios(type_ratios, min_ratio=0.0):
    """把互作类型比例 dict 格式化成紧凑字符串"""
    if not type_ratios:
        return ""
    items = [(k, float(v)) for k, v in type_ratios.items() if float(v) > float(min_ratio)]
    if not items:
        return ""
    items.sort(key=lambda x: (-x[1], x[0]))
    return ";".join([f"{k}={v:.4f}" for k, v in items])

# 汇总输出表头
SUMMARY_HEADERS = [
    'Input',
    'hotspot_residue_hits',            # 占据 topK 热点残基数量（不加权）
    'hotspot_residue_hit_pct',         # 百分比
    'hotspot_weighted_hits',           # 【修正项】按每个残基自身的互作比例加权求和
    'hotspot_weighted_hit_pct',        # 加权百分比
    'global_pool_type_ratios',         # 整个热点池的平均比例（供参考）
]

def extract_receptor_residue_interactions(xml_file):
    """解析 PLIP report.xml"""
    residue_map = {}
    if not os.path.exists(xml_file):
        return residue_map

    def _ensure_key(key):
        if key not in residue_map:
            residue_map[key] = {t: 0 for t in INTERACTION_TYPES}
        return residue_map[key]

    def _get_res_key(node):
        resnr = node.findtext('resnr')
        restype = node.findtext('restype')
        reschain = node.findtext('reschain')
        if resnr is None or restype is None or reschain is None:
            return None
        return f"{reschain}:{resnr}:{restype}"

    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        for site in root.findall('.//bindingsite'):
            interactions = site.find('interactions')
            if interactions is None: continue
            
            # 提取各类互作
            for itype, tag in [('hydrophobic_interactions', 'hydrophobic_interaction'),
                               ('salt_bridges', 'salt_bridge'),
                               ('pi_stacks', 'pi_stack'),
                               ('pi_cation_interactions', 'pi_cation_interaction'),
                               ('metal_complexes', 'metal_complex')]:
                nodes = interactions.find(itype)
                if nodes is not None:
                    # 映射回 INTERACTION_TYPES 定义的 key
                    map_key = itype.replace('pi_stacks', 'pi_stacking').replace('pi_cation_interactions', 'cation_pi')
                    for n in nodes.findall(tag):
                        key = _get_res_key(n)
                        if key: _ensure_key(key)[map_key] += 1
            
            # 氢键处理
            hb_nodes = interactions.find('hydrogen_bonds')
            if hb_nodes is not None:
                for hb in hb_nodes.findall('hydrogen_bond'):
                    key = _get_res_key(hb)
                    if key:
                        sc = hb.find('sidechain')
                        if sc is not None and sc.text == 'False':
                            _ensure_key(key)['hb_mainchain'] += 1
                        else:
                            _ensure_key(key)['hb_sidechain'] += 1
        return residue_map
    except Exception:
        return residue_map

def process_pdb_file(pdb_path, peptide_chain):
    """执行 PLIP 并提取数据"""
    try:
        tmp_dir = os.path.abspath(f"./plip_workdir_{os.getpid()}")
        os.makedirs(tmp_dir, exist_ok=True)
        file_name = os.path.basename(pdb_path)
        temp_pdb = os.path.join(tmp_dir, f"tmp_{os.getpid()}.pdb")
        
        if pdb_path.endswith('.gz'):
            with gzip.open(pdb_path, 'rb') as f_in, open(temp_pdb, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        else:
            shutil.copy(pdb_path, temp_pdb)

        output_path = os.path.join(tmp_dir, "out")
        os.system(f"plip -f {temp_pdb} --peptides {peptide_chain} -x -o {output_path} --quiet --maxthreads 1")
        xml_file = os.path.join(output_path, "report.xml")
        residue_interactions = extract_receptor_residue_interactions(xml_file)
        
        if os.path.exists(tmp_dir): shutil.rmtree(tmp_dir)
        return {"file_name": file_name, "residue_interactions": residue_interactions}
    except Exception:
        return {"file_name": os.path.basename(pdb_path), "residue_interactions": {}}

def _sum_counts(counts_dict):
    return sum(int(counts_dict.get(t, 0)) for t in INTERACTION_TYPES)

def compute_hotspots(results, topk):
    """【逻辑修改】计算每个残基特异性的互作比例分布"""
    global_totals = {}
    global_type_counts = {}

    for r in results:
        rmap = r.get("residue_interactions", {}) or {}
        for res_key, counts in rmap.items():
            tot = _sum_counts(counts)
            if tot <= 0: continue
            global_totals[res_key] = global_totals.get(res_key, 0) + tot
            if res_key not in global_type_counts:
                global_type_counts[res_key] = {tt: 0 for tt in INTERACTION_TYPES}
            for tt in INTERACTION_TYPES:
                global_type_counts[res_key][tt] += int(counts.get(tt, 0))

    sorted_res = sorted(global_totals.items(), key=lambda kv: kv[1], reverse=True)
    top_set = set([rk for rk, _ in sorted_res[:topk]])
    
    # 核心：计算每个残基专属的比例字典
    per_residue_ratios = {}
    agg_type_counts = {tt: 0 for tt in INTERACTION_TYPES}
    agg_total = 0
    
    for rk in top_set:
        cdict = global_type_counts.get(rk, {})
        res_total = _sum_counts(cdict)
        per_residue_ratios[rk] = {
            tt: (cdict[tt] / res_total) if res_total > 0 else 0.0 
            for tt in INTERACTION_TYPES
        }
        # 同时累加全局统计用于输出参考
        for tt in INTERACTION_TYPES: agg_type_counts[tt] += cdict[tt]
        agg_total += res_total

    global_pool_ratios = {tt: (agg_type_counts[tt] / agg_total) if agg_total > 0 else 0.0 for tt in INTERACTION_TYPES}

    return {
        "topk": len(top_set),
        "top_set": top_set,
        "per_residue_ratios": per_residue_ratios, # 关键返回项
        "global_pool_ratios": global_pool_ratios,
        "global_totals": global_totals,
        "global_type_counts": global_type_counts,
        "agg_type_counts_topk": agg_type_counts,
        "agg_total_topk": agg_total
    }

def run_analysis(input_list_file, output_csv_file, peptide_chain, n_jobs, topk, save_ranking=False):
    """执行分析"""
    if not os.path.exists(input_list_file): return
    with open(input_list_file, 'r') as f:
        pdb_list = [line.strip() for line in f if line.strip()]

    print(f"Processing: {input_list_file} ({len(pdb_list)} files)")
    results = []
    with tqdm(total=len(pdb_list), desc="PLIP Processing") as pbar:
        with Pool(processes=n_jobs) as pool:
            worker_func = partial(process_pdb_file, peptide_chain=peptide_chain)
            for result in pool.imap_unordered(worker_func, pdb_list):
                results.append(result)
                pbar.update(1)

    hotspot_info = compute_hotspots(results, topk)
    k = hotspot_info["topk"]
    top_set = hotspot_info["top_set"]
    per_res_ratios = hotspot_info["per_residue_ratios"]
    global_ratios_str = format_type_ratios(hotspot_info["global_pool_ratios"])

    # 结果写入
    with open(output_csv_file, 'w', newline='') as f_out:
        writer = csv.writer(f_out)
        writer.writerow(SUMMARY_HEADERS)

        for r in results:
            fname = r.get("file_name", "")
            rmap = r.get("residue_interactions", {}) or {}
            hit_residues = set(rmap.keys()).intersection(top_set)
            
            # 【修正逻辑】加权计算：基于该残基自身的历史互作偏好
            weighted_hits = 0.0
            for rk in hit_residues:
                # 获取当前复合物中该残基产生的互作类型
                current_types = [tt for tt in INTERACTION_TYPES if int(rmap[rk].get(tt, 0)) > 0]
                # 获取该残基专属的统计权重
                specific_weights = per_res_ratios.get(rk, {})
                
                # 累加命中类型的权重，单个残基贡献上限为 1.0
                res_score = sum(float(specific_weights.get(tt, 0.0)) for tt in current_types)
                weighted_hits += min(1.0, res_score)

            hit_n = len(hit_residues)
            row = [
                fname, hit_n, round(100*hit_n/k, 4) if k>0 else 0,
                round(weighted_hits, 6),
                round(100*weighted_hits/k, 4) if k>0 else 0,
                global_ratios_str
            ]
            writer.writerow(row)

def main():
    parser = argparse.ArgumentParser(description='PLIP Hotspot Analyzer (Per-Residue Weighted)')
    parser.add_argument('-i', '--input', required=True, help='Input PDB list file OR directory')
    parser.add_argument('-o', '--output', default='plip_hotspots.csv', help='Output file/dir')
    parser.add_argument('-p', '--peptide', default='L', help='Peptide chain ID')
    parser.add_argument('-c', '--cores', type=int, default=-1, help='CPU cores')
    parser.add_argument('--topk', type=int, default=20, help='TopK residues')
    
    args = parser.parse_args()
    n_jobs = cpu_count() - 1 if args.cores == -1 else args.cores

    if os.path.isdir(args.input):
        list_files = [os.path.join(args.input, f) for f in os.listdir(args.input) if f.endswith('.list')]
        os.makedirs(args.output, exist_ok=True)
        for lf in list_files:
            out_name = os.path.join(args.output, os.path.splitext(os.path.basename(lf))[0] + "_plip.csv")
            run_analysis(lf, out_name, args.peptide, n_jobs, args.topk)
    else:
        run_analysis(args.input, args.output, args.peptide, n_jobs, args.topk)

if __name__ == "__main__":
    main()
