#!/usr/bin/env python3

import os
import argparse
import numpy as np
import biotite.structure as struc
from biotite.structure.io.pdb import PDBFile
from tqdm import tqdm


def read_structure(path):
    """读取PDB文件并返回结构对象"""
    pdb = PDBFile.read(path)
    arrays = pdb.get_structure()
    array = arrays[0]  # 取第一个模型
    return array


def get_atom_pos(residue, name):
    """获取残基中指定原子的坐标"""
    mask = (residue.atom_name == name)
    idx = np.nonzero(mask)[0]
    return residue.coord[idx[0]] if idx.size > 0 else None


def ca_chirality(N, CA, C, CB):
    """计算CA的手性（L/D）"""
    vN = N - CA
    vC = C - CA
    vB = CB - CA
    normal = np.cross(vN, vC)
    return "D" if float(np.dot(normal, vB)) < 0.0 else "L"


def residue_chirality(residue):
    """判断残基的手性类型"""
    if residue.res_name[0] == "GLY":  # 甘氨酸无手性碳
        return "G"
    # 获取关键原子坐标
    N = get_atom_pos(residue, "N")
    CA = get_atom_pos(residue, "CA")
    C = get_atom_pos(residue, "C")
    CB = get_atom_pos(residue, "CB")
    if any(x is None for x in (N, CA, C, CB)):  # 缺失关键原子
        return None
    return ca_chirality(N, CA, C, CB)


def parse_chains_arg(s):
    """解析链参数（逗号分隔的链ID）"""
    if not s:
        return None
    return [chain_id.strip() for chain_id in s.split(",")]


def has_opposite_chirality(file_path, target_chirality, chains=None):
    """检查文件中是否存在与目标手性相反的残基"""
    try:
        array = read_structure(file_path)
    except Exception as e:
        print(f"警告：无法读取文件 {file_path}，错误：{e}", file=sys.stderr)
        return False

    # 筛选指定链
    if chains is not None:
        chain_mask = np.isin(array.chain_id, chains)
        array = array[chain_mask]
        if len(array) == 0:  # 没有指定的链
            return False

    # 检查每个残基的手性
    opposite = "D" if target_chirality == "L" else "L"
    for residue in struc.residue_iter(array):
        chirality = residue_chirality(residue)
        if chirality == opposite:  # 发现反手性残基
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description="检测指定链中是否存在与目标手性相反的氨基酸")
    parser.add_argument("folder", help="包含PDB文件的文件夹（递归遍历）")
    parser.add_argument("-t", "--target", required=True, choices=["L", "D"], 
                        help="目标手性（必须是L或D）")
    parser.add_argument("-c", "--chains", help="指定链（逗号分隔，如'A,B,C'，不指定则检查所有链）")
    args = parser.parse_args()

    # 解析参数
    target_chirality = args.target
    chains = parse_chains_arg(args.chains)

    # 递归收集所有PDB文件
    pdb_files = []
    for root, _, files in os.walk(args.folder):
        for file in files:
            if file.lower().endswith(".pdb"):
                pdb_files.append(os.path.join(root, file))

    if not pdb_files:
        print("未找到任何PDB文件")
        return

    # 检查文件并收集问题文件
    problem_files = []
    for file in tqdm(pdb_files, desc="检测进度", unit="文件"):
        if has_opposite_chirality(file, target_chirality, chains):
            problem_files.append(file)

    # 输出结果
    print("\n===== 检测结果 =====")
    if problem_files:
        print(f"发现 {len(problem_files)} 个文件包含与目标手性（{target_chirality}）相反的残基：")
        for path in problem_files:
            print(f"- {path}")
    else:
        print(f"所有文件中未发现与目标手性（{target_chirality}）相反的残基")


if __name__ == "__main__":
    import sys  # 延迟导入，仅在主程序运行时需要
    main()
