import os
import shutil
from pathlib import Path

def filter_pdb_files(input_dir, output_dir):
    """
    筛选PDB文件并复制到输出文件夹
    条件：
    1. B链第二个氨基酸的名称为CYX
    2. 包含HETATM在内，B链的残基数量大于10
    """
    # 创建输出文件夹（若不存在）
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 遍历输入文件夹中所有PDB文件
    for filename in os.listdir(input_dir):
        if not filename.endswith(".pdb"):
            continue  # 只处理PDB文件
        
        pdb_path = os.path.join(input_dir, filename)
        try:
            with open(pdb_path, 'r') as f:
                lines = f.readlines()
        except Exception as e:
            print(f"读取文件 {filename} 失败: {e}")
            continue
        
        # 收集B链的残基信息（残基序号、插入码、残基名称）
        # 格式：列表元素为 (res_seq, ins_code, res_name)
        b_chain_residues = []
        for line in lines:
            # 只处理ATOM和HETATM记录（包含残基信息）
            if line.startswith(('ATOM', 'HETATM')):
                # PDB格式固定列宽解析：
                # 链ID：第22列（0-based索引21）
                chain_id = line[21].strip()
                if chain_id != 'C':
                    continue  # 只关注B链
                
                # 残基名称：第17-19列（0-based 16-18）
                res_name = line[17:20].strip()
                
                # 残基序号：第23-26列（0-based 22-25）
                res_seq = line[22:26].strip()
                
                # 插入码：第27列（0-based 26）
                ins_code = line[26].strip()
                
                # 记录残基信息（去重：同一残基序号+插入码视为同一残基）
                residue_key = (res_seq, ins_code)
                if not any(r[0] == res_seq and r[1] == ins_code for r in b_chain_residues):
                    b_chain_residues.append((res_seq, ins_code, res_name))
        
        # 检查条件1：B链至少有2个残基，且第二个残基是CYX
        condition1 = False
        # 检查条件2：B链残基数量（含HETATM）>10
        condition2 = len(b_chain_residues) > 10
        
        if len(b_chain_residues) >= 2:
            # 对残基按序号（转为整数）和插入码排序（确保顺序正确）
            # 插入码为空的排在前面，非空按字母序
            sorted_residues = sorted(
                b_chain_residues,
                key=lambda x: (int(x[0]), x[1])
            )
            # 第二个残基（索引1）的名称是否为CYX
            condition1 = sorted_residues[1][2] == 'CYX'
        
        # 同时满足两个条件则复制文件
        '''
        if condition1 and condition2:
            dest_path = os.path.join(output_dir, filename)
            shutil.copy2(pdb_path, dest_path)  # 保留文件元数据
            print(f"已筛选并复制: {filename}")
        '''
        if condition1 and condition2:
        # 分离文件名和扩展名（如 "1.pdb" → base_name="1", ext=".pdb"）
            base_name, ext = os.path.splitext(filename)

        # 检查基础名是否为纯数字（确保可以转换为整数）
            if base_name.isdigit():
                # 原数字+2000，生成新的基础名
                new_base = str(int(base_name) + 1000)
                # 拼接新文件名（如 "2001.pdb"）
                new_filename = f"{new_base}{ext}"
            else:
                # 若基础名不是数字，可选择保持原名或跳过（根据需求调整）
                new_filename = filename  # 这里选择保持原名，避免报错

            # 构建新的目标路径
            dest_path = os.path.join(output_dir, new_filename)
            shutil.copy2(pdb_path, dest_path)
            print(f"已筛选并复制: {filename} → {new_filename}")  # 打印新旧文件名对应关系

if __name__ == "__main__":
    # 输入文件夹（存放原始PDB文件）
    INPUT_DIR = "7s5g_mirror_generation_002/CyclicPeptide/candidates/7s5g_clean_mirror/mirror_back_02/"  # 替换为你的输入文件夹路径
    # 输出文件夹（存放筛选后的PDB文件)
    OUTPUT_DIR = "7s5g_D_disulfide"  # 替换为你的输出文件夹路径
    
    filter_pdb_files(INPUT_DIR, OUTPUT_DIR)
    print("筛选完成！")
