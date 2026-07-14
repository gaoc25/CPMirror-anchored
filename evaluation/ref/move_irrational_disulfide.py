import numpy as np
import biotite.structure.io as structio
import biotite.structure as struct
import argparse as args
from collections import Counter
import os
import tqdm

def check_disulfide(pdb_dir):
    os.makedirs(os.path.join(pdb_dir, 'failed'), exist_ok=True)
    for entry in tqdm.tqdm(os.scandir(pdb_dir), desc='check disulfide', total = 1000):
        good = True
        if entry.is_file() and entry.name.endswith(".pdb"):
            array = structio.load_structure(entry.path)
            chain_mask = (array.chain_id == 'A')
            chain_A_array = array[chain_mask]
            residue_starts = struct.get_residue_starts(chain_A_array)
            res_names = chain_A_array[residue_starts].res_name
            count_names = Counter(res_names)
            if res_names[0] != '255' or res_names[-1] != '275' or res_names[-2] != 'CYX' or res_names[1] != 'CYX':
                good = False
            elif count_names['CYS'] != 0:
                good = False
        if not good:
            os.rename(entry.path, os.path.join(pdb_dir, 'failed', entry.name))
        
    

if __name__ == '__main__':
    parser = args.ArgumentParser()
    parser.add_argument('-i', '--input', type=str, required=True, help='input pdb dir')
    args = parser.parse_args()
    
    check_disulfide(args.input)
