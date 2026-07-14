import numpy as np
import biotite.structure.io as structio
import biotite.structure as struct
import argparse as args
from collections import Counter
import os
import tqdm
from multiprocessing import Pool

def rename_residue(pdb_file):
    array = structio.load_structure(pdb_file, include_bonds=True)
    mask1 = array.res_name == '255'
    mask2 = array.res_name == '275'
    mask3 = array.res_name == 'CYX'
    mask4 = array.res_name == 'ASX'
    mask5 = array.res_name == 'LYX'
    array.res_name[mask1] = 'ACE'
    array.res_name[mask2] = 'NME'
    array.res_name[mask3] = 'CYS'
    array.res_name[mask4] = 'ASP'
    array.res_name[mask5] = 'LYS'
    structio.save_structure(pdb_file, array)

if __name__ == '__main__':
    parser = args.ArgumentParser()
    parser.add_argument('-i', '--input', type=str, required=True, help='input pdb dir')
    args = parser.parse_args()

    pdb_files = [
        os.path.join(args.input, pdb_file)
        for pdb_file in os.listdir(args.input)
        if pdb_file.endswith('.pdb')
    ]
    
    with Pool(16) as p:
        futures = [
            p.apply_async(rename_residue, (pdb_path,))
            for pdb_path in pdb_files
        ]

        results = []
        for f in tqdm.tqdm(futures, total=len(futures), desc='rename residue'):
            results.append(f.get())
