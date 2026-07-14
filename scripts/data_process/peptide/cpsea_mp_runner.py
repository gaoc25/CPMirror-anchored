
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, argparse, json, multiprocessing as mp
from tqdm import tqdm

from data.mmap_dataset import compress
from utils.logger import print_log
import scripts.data_process.peptide.cpsea as cpsea 

def _process_shard(shard_id, shard_dict, out_dir, pocket_th, remove_het):
    part_bin = os.path.join(out_dir, f"data.bin.part.{shard_id:04d}")
    part_idx = os.path.join(out_dir, f"index.part.{shard_id:04d}")
    os.makedirs(out_dir, exist_ok=True)
    with open(part_bin, "wb") as fb, open(part_idx, "w") as fi:
        for _id, x, properties, _entry_idx in cpsea.process_iterator(shard_dict, pocket_th, remove_het):
            b = compress(x)
            start = fb.tell()
            fb.write(b)
            end = fb.tell()
            fi.write(f"{_id}\t{start}\t{end}\t{json.dumps(properties, ensure_ascii=False)}\n")
    return shard_id, len(shard_dict)

def _merge_parts(out_dir, n_shards):
    final_bin = os.path.join(out_dir, "data.bin")
    final_idx = os.path.join(out_dir, "index.txt")
    offset = 0
    with open(final_bin, "wb") as fb, open(final_idx, "w") as fi:
        for sid in range(n_shards):
            pbin = os.path.join(out_dir, f"data.bin.part.{sid:04d}")
            pidx = os.path.join(out_dir, f"index.part.{sid:04d}")
            if not os.path.exists(pbin):
                continue
            with open(pbin, "rb") as pb:
                while True:
                    chunk = pb.read(64*1024*1024)
                    if not chunk: break
                    fb.write(chunk)
            with open(pidx, "r") as pi:
                for line in pi:
                    _id, s, e, props = line.rstrip("\n").split("\t", 3)
                    s, e = int(s)+offset, int(e)+offset
                    fi.write(f"{_id}\t{s}\t{e}\t{props}\n")
            offset = fb.tell()
            try:
                os.remove(pbin); os.remove(pidx)
            except Exception:
                pass

def build_indexes(index_path, root_dir):
    indexes = {}
    with open(index_path, "r") as f:
        for line in f:
            if not line.strip(): continue
            parts = line.rstrip("\n").split("\t")
            pdb_id = parts[0]
            rec_chain = parts[1]
            pep_chain = parts[2]
            # CPSea uses gz PDBs under <root_dir>/pdbs/<pdb_id>.pdb.gz
            pdb_path = os.path.join(root_dir, "pdbs", pdb_id + ".pdb.gz")
            indexes[pdb_id] = {"rec_chain": rec_chain, "pep_chain": pep_chain, "pdb_path": pdb_path}
    return indexes

def create_mmap_parallel(indexes, out_dir, pocket_th, remove_het, n_procs=8, n_shards=256):
    keys = list(indexes.keys())
    if n_shards < n_procs:
        n_shards = n_procs
    shards = [dict() for _ in range(n_shards)]
    for i,k in enumerate(keys):
        shards[i % n_shards][k] = indexes[k]
    with mp.Pool(processes=n_procs) as pool:
        jobs = []
        for sid, shard in enumerate(shards):
            if not shard: continue
            jobs.append(pool.apply_async(_process_shard, (sid, shard, out_dir, pocket_th, remove_het)))
        for j in tqdm(jobs, desc="CPSea shards", ascii=True):
            j.get()
    _merge_parts(out_dir, n_shards)
    print_log(f"Parallel build done. Output at {out_dir}")

def parse():
    parser = argparse.ArgumentParser("CPSea parallel mmap builder")
    parser.add_argument("--index", required=True, type=str, help="Index file (tsv: pdb_id\\trec_chain\\tpep_chain)")
    parser.add_argument("--root_dir", required=True, type=str, help="Parent directory containing 'pdbs/'")
    parser.add_argument("--out_dir", required=True, type=str, help="Output directory")
    parser.add_argument("--pocket_th", type=float, default=20.0)
    parser.add_argument("--remove_het", action="store_true")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    parser.add_argument("--shards", type=int, default=(os.cpu_count() or 8) * 16)
    return parser.parse_args()

def main():
    args = parse()
    os.makedirs(args.out_dir, exist_ok=True)
    idx = build_indexes(args.index, args.root_dir)
    create_mmap_parallel(idx, args.out_dir, args.pocket_th, args.remove_het, args.workers, args.shards)

if __name__ == "__main__":
    main()
