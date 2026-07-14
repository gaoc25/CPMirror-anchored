import os
import re
import csv
import sys
import time
import shutil
import uuid
import warnings
import argparse
import subprocess
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from functools import partial
from typing import Dict
from Bio import PDB

warnings.filterwarnings("ignore")

# Tool paths
VINA_PATH = '/data_hdd/home/yangziyi/Tools/autodock_vina_1_1_2_linux_x86/bin/vina'
MGL_PYTHON = '/data_hdd/home/yangziyi/Tools/mgltools_x86_64Linux2_1.5.6/bin/pythonsh'
PREP_LIGAND = '/data_hdd/home/yangziyi/Tools/mgltools_x86_64Linux2_1.5.6/MGLToolsPckgs/AutoDockTools/Utilities24/prepare_ligand4.py'
PREP_RECEPTOR = '/data_hdd/home/yangziyi/Tools/mgltools_x86_64Linux2_1.5.6/MGLToolsPckgs/AutoDockTools/Utilities24/prepare_receptor4.py'

def load_ref_tsv(path):
    """Load TSV mapping: col1=4-char id, col3=ligand chain ID."""
    mp = {}
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if (not ln) or ln.startswith("#"):
                continue
            parts = ln.split("\t")
            if len(parts) < 3:
                continue
            k = parts[0].strip()
            if not k:
                continue
            k4 = k[:4]
            lig = parts[2].strip()
            if (len(k4) != 4) or (not lig):
                continue
            mp[k4] = lig
    return mp

def is_valid_pdbqt(path):
    """Checks if the file is a valid PDBQT by checking the first line."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    with open(path, 'r') as f:
        line = f.readline()
        return any(line.startswith(tag) for tag in ["REMARK", "ROOT", "ATOM", "HETATM", "MODEL"])

def run_mgl_tool(cmd, output_path):
    """Executes MGLTools and validates output."""
    for _ in range(2):
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if is_valid_pdbqt(output_path):
            return True
        time.sleep(0.5)
    return False

def compute_vina_box_from_chain(chain, padding=8.0, min_size=18.0):
    coords = [a.get_coord() for a in chain.get_atoms()]
    if not coords:
        raise ValueError('Ligand has no atoms')
    min_x = min(c[0] for c in coords); max_x = max(c[0] for c in coords)
    min_y = min(c[1] for c in coords); max_y = max(c[1] for c in coords)
    min_z = min(c[2] for c in coords); max_z = max(c[2] for c in coords)
    cx = (min_x + max_x) / 2.0; cy = (min_y + max_y) / 2.0; cz = (min_z + max_z) / 2.0
    sx = max((max_x - min_x) + 2.0 * padding, min_size)
    sy = max((max_y - min_y) + 2.0 * padding, min_size)
    sz = max((max_z - min_z) + 2.0 * padding, min_size)
    return cx, cy, cz, sx, sy, sz

def process_pdb_file(pdb_path, minimize=False, ligand_order='first', ligand_chain_id=None, require_ref=False):
    tmp_dir = os.path.abspath(os.path.join("./tmp_vina", str(uuid.uuid4())))
    try:
        os.makedirs(tmp_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(pdb_path))[0]
        
        parser = PDB.PDBParser(QUIET=True)
        structure = parser.get_structure(base_name, pdb_path)
        model = next(structure.get_models())
        chains = list(model.get_chains())
        
        if len(chains) != 2:
            return base_name, "Error: Chain count != 2"

        # Assign receptor / ligand
        if require_ref:
            if ligand_chain_id is None:
                return base_name, "Error: No ref mapping"
            lig_chain = None
            for c in chains:
                if c.id == ligand_chain_id:
                    lig_chain = c
                    break
            if lig_chain is None:
                return base_name, f"Error: Ligand chain {ligand_chain_id} not found"
            rec_chain = chains[0] if lig_chain is chains[1] else chains[1]
        else:
            if ligand_order == 'first':
                lig_chain, rec_chain = chains[0], chains[1]
            else:
                lig_chain, rec_chain = chains[1], chains[0]

        r_pdb = os.path.join(tmp_dir, f"{base_name}_R.pdb")
        l_pdb = os.path.join(tmp_dir, f"{base_name}_L.pdb")
        
        io = PDB.PDBIO()
        for chain, path in [(rec_chain, r_pdb), (lig_chain, l_pdb)]:
            struct = PDB.Structure.Structure(base_name)
            mdl = PDB.Model.Model(0)
            struct.add(mdl)
            mdl.add(chain.copy())
            io.set_structure(struct)
            io.save(path)

        r_pdbqt = os.path.join(tmp_dir, f"{base_name}_R.pdbqt")
        l_pdbqt = os.path.join(tmp_dir, f"{base_name}_L.pdbqt")

        # 1. Prepare Receptor
        if not run_mgl_tool([MGL_PYTHON, PREP_RECEPTOR, '-r', r_pdb, '-o', r_pdbqt, '-A', 'checkhydrogens'], r_pdbqt):
            return base_name, "Prep_Error: Receptor invalid"

        # 2. Prepare Ligand (Try ligand script, fallback to receptor script)
        success_l = run_mgl_tool([MGL_PYTHON, PREP_LIGAND, '-l', l_pdb, '-o', l_pdbqt, '-A', 'checkhydrogens'], l_pdbqt)
        if not success_l:
            success_l = run_mgl_tool([MGL_PYTHON, PREP_RECEPTOR, '-r', l_pdb, '-o', l_pdbqt, '-A', 'checkhydrogens'], l_pdbqt)
        
        if not success_l:
            return base_name, "Prep_Error: Ligand invalid"

        # 3. Vina Execution
        vina_cmd = [VINA_PATH, '--receptor', r_pdbqt, '--ligand', l_pdbqt, '--cpu', '1']
        vina_cmd.append('--local_only' if minimize else '--score_only')
        cx, cy, cz, sx, sy, sz = compute_vina_box_from_chain(lig_chain)
        vina_cmd += ['--center_x', f'{cx:.3f}', '--center_y', f'{cy:.3f}', '--center_z', f'{cz:.3f}',
                    '--size_x', f'{sx:.3f}', '--size_y', f'{sy:.3f}', '--size_z', f'{sz:.3f}']

        result = subprocess.run(vina_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            err = result.stderr.strip().split('\n')[0]
            return base_name, f"Vina_Fatal: {err[:50]}"

        # 4. Parse Affinity
        affinity_match = re.search(r'Affinity:\s+([-\d.]+)', result.stdout)
        if affinity_match:
            return base_name, affinity_match.group(1)
        
        if minimize:
            for line in result.stdout.splitlines():
                if re.match(r'^\s+1\s+', line):
                    return base_name, line.split()[1]
        
        return base_name, "Error: No score"

    except Exception as e:
        return os.path.basename(pdb_path), f"System_Error: {str(e)}"
    finally:
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)

def csv_callback(data, tbar, writer):
    writer.writerow(data)
    tbar.update(1)

def main():
    parser = argparse.ArgumentParser(description='Batch Vina Scoring with custom ligand order')
    parser.add_argument('-i', '--input', required=True, help='PDB list file')
    parser.add_argument('-o', '--output', default='vina_results.csv', help='Output CSV')
    parser.add_argument('-p', '--jobs', type=int, default=1, help='Number of processes')
    parser.add_argument('--minimize', action='store_true', help='Perform local minimization')
    parser.add_argument('--ligand', choices=['first', 'second'], default='first', 
                        help='Which chain is the ligand? (first or second in PDB)')
    parser.add_argument('--ref', default=None,
                        help='TSV mapping file: col1=4-char id, col3=ligand chain ID. If provided, ignores --ligand and uses TSV to select ligand chain by chain ID.')
    args = parser.parse_args()

    with open(args.input, 'r') as f:
        pdb_files = [line.strip() for line in f if line.strip()]

    ref_map = None
    require_ref = False
    if args.ref:
        ref_map = load_ref_tsv(args.ref)
        require_ref = True

    n_jobs = args.jobs if args.jobs != -1 else max(1, cpu_count() - 1)
    
    with open(args.output, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["input", "affinity"])
        tbar = tqdm(total=len(pdb_files))
        
        pool = Pool(processes=n_jobs)
        worker_func = partial(process_pdb_file, minimize=args.minimize, ligand_order=args.ligand)
        
        for pdb_file in pdb_files:
            ligand_chain_id = None
            if ref_map is not None:
                key = os.path.basename(pdb_file)[:4]
                ligand_chain_id = ref_map.get(key)
            pool.apply_async(worker_func,
                             args=(pdb_file,),
                             kwds={'ligand_chain_id': ligand_chain_id, 'require_ref': require_ref},
                             callback=lambda x: csv_callback(x, tbar, writer))
        pool.close()
        pool.join()

if __name__ == "__main__":
    main()


