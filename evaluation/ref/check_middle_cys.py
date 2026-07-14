import json
import argparse
import os
import shutil

def main():
    # 设置命令行参数
    parser = argparse.ArgumentParser(description='处理JSONL文件并移动符合条件的PDB文件')
    parser.add_argument('jsonl_path', help='JSONL文件的路径')
    parser.add_argument('source_dir', help='存放PDB文件的源文件夹路径')
    parser.add_argument('target_dir', help='目标文件夹路径（用于存放被移动的PDB文件）')
    args = parser.parse_args()

    # 存储不符合条件的n值
    bad_n_values = []

    # 读取并解析JSONL文件
    try:
        with open(args.jsonl_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    # 解析单行JSON
                    data = json.loads(line.strip())
                    
                    # 提取必要字段
                    gen_seq = data.get('gen_seq', '')
                    n_value = data.get('n')

                    # 检查字段是否存在
                    if n_value is None:
                        print(f"警告：第{line_num}行缺少'n'字段，已跳过")
                        continue
                    if not gen_seq:
                        print(f"警告：第{line_num}行'n={n_value}'缺少'gen_seq'字段，已跳过")
                        continue

                    # 检查gen_seq中是否包含'C'
                    if 'C' in gen_seq:
                        bad_n_values.append(n_value)
                        print(f"发现不符合条件的条目：n={n_value}（第{line_num}行）")

                except json.JSONDecodeError:
                    print(f"警告：第{line_num}行不是有效的JSON格式，已跳过")
                    continue

    except FileNotFoundError:
        print(f"错误：找不到JSONL文件 '{args.jsonl_path}'")
        return
    except Exception as e:
        print(f"读取文件时发生错误：{str(e)}")
        return

    # 去重处理（防止重复的n值）
    bad_n_values = list(set(bad_n_values))
    print(f"\n共发现 {len(bad_n_values)} 个不符合条件的n值")

    # 创建目标文件夹（如果不存在）
    try:
        os.makedirs(args.target_dir, exist_ok=True)
        print(f"目标文件夹已准备就绪：{args.target_dir}")
    except Exception as e:
        print(f"创建目标文件夹时发生错误：{str(e)}")
        return

    # 移动PDB文件
    moved_count = 0
    for n in bad_n_values:
        pdb_filename = f"{n}.pdb"
        source_path = os.path.join(args.source_dir, pdb_filename)
        target_path = os.path.join(args.target_dir, pdb_filename)

        # 检查源文件是否存在
        if not os.path.exists(source_path):
            print(f"警告：PDB文件 '{pdb_filename}' 在源文件夹中不存在，已跳过")
            continue

        # 移动文件
        try:
            shutil.move(source_path, target_path)
            moved_count += 1
            print(f"已移动：{pdb_filename}")
        except Exception as e:
            print(f"移动文件 '{pdb_filename}' 时发生错误：{str(e)}")

    print(f"\n操作完成，共移动了 {moved_count} 个PDB文件")

if __name__ == '__main__':
    main()
