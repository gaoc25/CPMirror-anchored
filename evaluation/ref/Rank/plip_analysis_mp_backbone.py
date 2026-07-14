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

# 更新后的表头
FIXED_HEADERS = [
    'Input',
    'hydrophobic_interactions',
    'hb_mainchain',
    'hb_sidechain',
    'salt_bridges',
    'pi_stacking',
    'cation_pi',
    'metal_complexes',
    'hb_mainchain_ratio',       # 氢键内主链比例
    'overall_mainchain_ratio'   # 总互作(侧链性质)中主链氢键比例
]

def count_detailed_interactions(xml_file):
    """解析 XML 统计互作数量"""
    counts = {h: 0 for h in FIXED_HEADERS[1:]}
    if not os.path.exists(xml_file):
        return counts

    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        for site in root.findall('.//bindingsite'):
            interactions = site.find('interactions')
            if interactions is None:
                continue

            # 1. 疏水作用
            hydro = interactions.find('hydrophobic_interactions')
            if hydro is not None:
                counts['hydrophobic_interactions'] += len(hydro.findall('hydrophobic_interaction'))

            # 2. 氢键 (区分主侧链: sidechain标签)
            hb_nodes = interactions.find('hydrogen_bonds')
            if hb_nodes is not None:
                for hb in hb_nodes.findall('hydrogen_bond'):
                    sc_tag = hb.find('sidechain')
                    if sc_tag is not None and sc_tag.text == 'False':
                        counts['hb_mainchain'] += 1
                    else:
                        counts['hb_sidechain'] += 1

            # 3. 盐桥 (不再区分主侧链)
            sb_nodes = interactions.find('salt_bridges')
            if sb_nodes is not None:
                counts['salt_bridges'] += len(sb_nodes.findall('salt_bridge'))

            # 4. Pi-Stacking
            pi_nodes = interactions.find('pi_stacks')
            if pi_nodes is not None:
                counts['pi_stacking'] += len(pi_nodes.findall('pi_stack'))

            # 5. Cation-Pi
            cp_nodes = interactions.find('pi_cation_interactions')
            if cp_nodes is not None:
                counts['cation_pi'] += len(cp_nodes.findall('pi_cation_interaction'))

            # 6. Metal Complexes
            mc_nodes = interactions.find('metal_complexes')
            if mc_nodes is not None:
                counts['metal_complexes'] += len(mc_nodes.findall('metal_complex'))
        
        # --- 计算比例 ---
        # 1. 氢键内部主链比例
        hb_total = counts['hb_mainchain'] + counts['hb_sidechain']
        counts['hb_mainchain_ratio'] = round(counts['hb_mainchain'] / hb_total, 4) if hb_total > 0 else 0.0000

        # 2. 总体主链比例
        # 分母 = 疏水 + 氢键总和 + 盐桥 + PiStacking + CationPi + Metal
        total_all = (counts['hydrophobic_interactions'] + hb_total + 
                     counts['salt_bridges'] + counts['pi_stacking'] + 
                     counts['cation_pi'] + counts['metal_complexes'])
        counts['overall_mainchain_ratio'] = round(counts['hb_mainchain'] / total_all, 4) if total_all > 0 else 0.0000
                        
        return counts
    except Exception as e:
        print(f"\n[Error] Failed to parse XML {xml_file}: {e}", file=sys.stderr)
        return counts

def process_pdb_file(pdb_path, peptide_chain):
    """执行 PLIP 并提取数据"""
    try:
        tmp_dir = os.path.abspath(f"./plip_workdir_{os.getpid()}")
        os.makedirs(tmp_dir, exist_ok=True)
        
        file_name = os.path.basename(pdb_path)
        base_name = file_name.split('.')[0]
        unique_id = f"{base_name}_{os.getpid()}"
        temp_pdb = os.path.join(tmp_dir, f"{unique_id}.pdb")
        
        if pdb_path.endswith('.gz'):
            with gzip.open(pdb_path, 'rb') as f_in:
                with open(temp_pdb, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
        else:
            shutil.copy(pdb_path, temp_pdb)
        
        output_path = os.path.join(tmp_dir, unique_id)
        command = f"plip -f {temp_pdb} --peptides {peptide_chain} -x -o {output_path} --quiet --maxthreads 1"
        os.system(command)
        
        xml_file = os.path.join(output_path, "report.xml")
        res_data = count_detailed_interactions(xml_file)
        
        # 清理
        if os.path.exists(tmp_dir): shutil.rmtree(tmp_dir)
        
        return {"file_name": file_name, "interactions": res_data}
    except Exception as e:
        return {"file_name": os.path.basename(pdb_path), "interactions": {}}

def run_analysis(input_list_file, output_csv_file, peptide_chain, n_jobs):
    """处理单个 list 文件并生成 CSV"""
    if not os.path.exists(input_list_file):
        print(f"Error: {input_list_file} not found.")
        return

    with open(input_list_file, 'r') as f:
        pdb_list = [line.strip() for line in f if line.strip()]

    print(f"Processing: {input_list_file} ({len(pdb_list)} files)")

    with open(output_csv_file, 'w', newline='') as f_out:
        writer = csv.writer(f_out)
        writer.writerow(FIXED_HEADERS)

        with tqdm(total=len(pdb_list), desc="Progress", leave=False) as pbar:
            with Pool(processes=n_jobs) as pool:
                worker_func = partial(process_pdb_file, peptide_chain=peptide_chain)
                for result in pool.imap_unordered(worker_func, pdb_list):
                    row = [result["file_name"]]
                    ints = result.get("interactions", {})
                    for header in FIXED_HEADERS[1:]:
                        row.append(ints.get(header, 0))
                    writer.writerow(row)
                    pbar.update(1)

def main():
    parser = argparse.ArgumentParser(description='PLIP Peptide-Protein Interaction Analyzer')
    parser.add_argument('-i', '--input', required=True, help='Input PDB list file OR directory containing .list files')
    parser.add_argument('-o', '--output', default='plip_results.csv', help='Output CSV file (ignored if input is a directory)')
    parser.add_argument('-p', '--peptide', default='L', help='Chain ID of the peptide (e.g., L)')
    parser.add_argument('-c', '--cores', type=int, default=-1, help='Number of CPU cores')
    
    args = parser.parse_args()
    n_jobs = cpu_count() - 1 if args.cores == -1 else args.cores

    # 判断输入是文件还是文件夹
    if os.path.isdir(args.input):
        print(f"Directory detected. Scanning for .list files in: {args.input}")
        list_files = [os.path.join(args.input, f) for f in os.listdir(args.input) if f.endswith('.list')]
        
        if not list_files:
            print("No .list files found in the directory.")
            return

        for lf in list_files:
            # 自动生成输出文件名: 原文件名(无后缀) + _plip.csv
            base_name = os.path.splitext(os.path.basename(lf))[0]
            out_name = f"{base_name}_plip.csv"
            run_analysis(lf, out_name, args.peptide, n_jobs)
    else:
        # 单文件处理
        run_analysis(args.input, args.output, args.peptide, n_jobs)

    print("\nAll tasks completed.")

if __name__ == "__main__":
    main()
