#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import tempfile
import freesasa
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

def get_chain_ids(file_path):
    """从 PDB 文件中提取前两个链的 ID"""
    chains = []
    with open(file_path, 'r') as f:
        for line in f:
            if line.startswith("ATOM") or line.startswith("HETATM"):
                chain_id = line[21].strip()
                if chain_id and chain_id not in chains:
                    chains.append(chain_id)
                if len(chains) >= 2:
                    break
    return chains

def isolate_chain_to_tmp(input_pdb, chain_id):
    """将指定的链提取到一个临时 PDB 文件中"""
    tmp = tempfile.NamedTemporaryFile(mode="w+", suffix=".pdb", delete=False)
    with open(input_pdb, 'r') as f:
        for line in f:
            if (line.startswith("ATOM") or line.startswith("HETATM")) and line[21].strip() == chain_id:
                tmp.write(line)
    tmp_path = tmp.name
    tmp.close()
    return tmp_path

def calculate_bsa_worker(file_path):
    """
    计算单个 PDB 的 BSA 逻辑
    """
    tmp_b_path = None
    try:
        # 1. 获取链信息 (假设 A 为第1条链, B 为第2条链)
        chain_ids = get_chain_ids(file_path)
        if len(chain_ids) < 2:
            return {"pdb_filename": os.path.basename(file_path), "error": "链数量少于2"}
        
        chainA_id = chain_ids[0]
        chainB_id = chain_ids[1]

        # 2. 计算复合物状态下 B 链的 SASA
        struct_complex = freesasa.Structure(file_path)
        result_complex = freesasa.calc(struct_complex)
        # 使用 freesasa 的 selection 语法选择 B 链原子的面积
        # 语法：'sel, chain B'
        sasa_b_complex = freesasa.selectArea([f'sel, chain {chainB_id}'], struct_complex, result_complex)['sel']

        # 3. 计算独立状态下 B 链的 SASA
        tmp_b_path = isolate_chain_to_tmp(file_path, chainB_id)
        struct_b_isolated = freesasa.Structure(tmp_b_path)
        sasa_b_isolated = freesasa.calc(struct_b_isolated).totalArea()

        # 4. 计算 BSA
        absBSA = sasa_b_isolated - sasa_b_complex
        relBSA = absBSA / sasa_b_isolated if sasa_b_isolated > 0 else 0

        return {
            "pdb_filename": os.path.basename(file_path),
            "chain_A": chainA_id,
            "chain_B": chainB_id,
            "sasa_B_isolated": f"{sasa_b_isolated:.4f}",
            "sasa_B_complex": f"{sasa_b_complex:.4f}",
            "absBSA": f"{absBSA:.4f}",
            "relBSA": f"{relBSA:.4f}"
        }

    except Exception as e:
        return {"pdb_filename": os.path.basename(file_path), "error": str(e)}
    finally:
        if tmp_b_path and os.path.exists(tmp_b_path):
            os.remove(tmp_b_path)

def main(input_dir, output_csv, num_workers=None):
    # 扫描文件
    print(f"正在扫描: {input_dir}")
    pdb_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith(('.pdb', '.ent')):
                pdb_files.append(os.path.join(root, file))
    
    if not pdb_files:
        print("未找到 PDB 文件。")
        return

    # 多进程执行
    results = []
    print(f"开始计算 (进程数: {num_workers or '自动'})...")
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(tqdm(executor.map(calculate_bsa_worker, pdb_files), 
                            total=len(pdb_files), 
                            desc="BSA 计算中",
                            unit="file"))

    # 写入结果
    fieldnames = ["pdb_filename", "chain_A", "chain_B", "sasa_B_isolated", "sasa_B_complex", "absBSA", "relBSA", "error"]
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"\n计算完成！结果保存至: {output_csv}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="计算复合物中 B 链的绝对和相对 BSA")
    p.add_argument("input_dir", help="输入 PDB 目录")
    p.add_argument("output_csv", help="输出 CSV 路径")
    p.add_argument("--workers", type=int, default=None, help="进程数")
    
    args = p.parse_args()
    main(args.input_dir, args.output_csv, num_workers=args.workers)
