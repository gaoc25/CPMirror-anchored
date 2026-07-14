#!/usr/bin/env python3
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

np = None
struc = None
PDBFile = None


AA20 = {
    "ALA", "ARG", "ASN", "ASP", "CYS",
    "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO",
    "SER", "THR", "TRP", "TYR", "VAL",
}

ALIASES = {
    "255": "ACE",
    "275": "NME",
    "CYX": "CYS",
    "ASX": "ASP",
    "LYX": "LYS",
}


def load_structure_libs():
    global np, struc, PDBFile
    if np is not None:
        return
    import numpy as _np
    import biotite.structure as _struc
    from biotite.structure.io.pdb import PDBFile as _PDBFile

    np = _np
    struc = _struc
    PDBFile = _PDBFile


def progress(iterable, **kwargs):
    try:
        from tqdm import tqdm
        return tqdm(iterable, **kwargs)
    except ImportError:
        return iterable


def read_array(path):
    load_structure_libs()
    return PDBFile.read(path).get_structure()[0]


def chain_array(array, chain_id):
    selected = array[array.chain_id == chain_id]
    if len(selected) == 0:
        raise ValueError(f"chain {chain_id} not found")
    return selected


def residue_names(array):
    return [residue.res_name[0] for residue in struc.residue_iter(array)]


def norm_res(name):
    return ALIASES.get(str(name).strip(), str(name).strip())


def same_res(name, expected):
    return norm_res(name) == norm_res(expected)


def is_cys(name):
    return norm_res(name) == "CYS"


def pass_sequence_check(names, cyclic_type):
    names = [norm_res(name) for name in names]
    if cyclic_type == "headtail":
        return all(name in AA20 for name in names)

    if cyclic_type == "disulf":
        if len(names) < 4:
            return False
        if not (same_res(names[0], "ACE") and same_res(names[1], "CYS") and same_res(names[-2], "CYS") and same_res(names[-1], "NME")):
            return False
        return not any(is_cys(name) for name in names[2:-2])

    if cyclic_type == "thioether":
        if len(names) < 3:
            return False
        if not (same_res(names[0], "ACE") and same_res(names[-2], "CYS") and same_res(names[-1], "NME")):
            return False
        return not any(is_cys(name) for name in names[1:-2])

    if cyclic_type == "isopep":
        if len(names) < 4:
            return False
        first_order = same_res(names[0], "ACE") and same_res(names[1], "LYS") and same_res(names[-2], "ASP") and same_res(names[-1], "NME")
        second_order = same_res(names[0], "ACE") and same_res(names[1], "ASP") and same_res(names[-2], "LYS") and same_res(names[-1], "NME")
        return first_order or second_order

    raise ValueError(f"unknown type: {cyclic_type}")


def get_atom_pos(residue, name):
    idx = np.nonzero(residue.atom_name == name)[0]
    return residue.coord[idx[0]] if idx.size > 0 else None


def residue_chirality(residue):
    if residue.res_name[0] == "GLY":
        return "G"
    n = get_atom_pos(residue, "N")
    ca = get_atom_pos(residue, "CA")
    c = get_atom_pos(residue, "C")
    cb = get_atom_pos(residue, "CB")
    if any(atom is None for atom in (n, ca, c, cb)):
        return None
    normal = np.cross(n - ca, c - ca)
    return "D" if float(np.dot(normal, cb - ca)) < 0.0 else "L"


def pass_chirality_check(array, target_chirality):
    opposite = "D" if target_chirality == "L" else "L"
    for residue in struc.residue_iter(array):
        if residue_chirality(residue) == opposite:
            return False
    return True


def has_atoms(residue, atom_names):
    present = {str(name).strip() for name in residue.atom_name}
    return set(atom_names).issubset(present)


def pass_sidechain_atom_check(array):
    for residue in struc.residue_iter(array):
        name = norm_res(residue.res_name[0])
        if name == "ASP" and not has_atoms(residue, {"CB", "CG", "OD1", "OD2"}):
            return False
        if name == "GLU" and not has_atoms(residue, {"CB", "CG", "CD", "OE1", "OE2"}):
            return False
    return True


def pdb_files(input_dir):
    for root, _, files in os.walk(input_dir):
        for filename in sorted(files):
            if filename.lower().endswith(".pdb"):
                yield os.path.join(root, filename)


def output_path(input_path, input_dir, output_dir, prefix):
    rel_path = os.path.relpath(input_path, input_dir)
    rel_dir, filename = os.path.split(rel_path)
    if prefix:
        prefix = prefix.rstrip("_") + "_"
        filename = prefix + filename
    return os.path.join(output_dir, rel_dir, filename)


def copy_with_renamed_residues(input_path, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(input_path) as fin, open(output_path, "w") as fout:
        for line in fin:
            if line.startswith(("ATOM", "HETATM", "TER")):
                res_name = line[17:20].strip()
                new_name = ALIASES.get(res_name)
                if new_name is not None:
                    line = line[:17] + f"{new_name:>3}" + line[20:]
            fout.write(line)


def clean_one(task):
    path, input_dir, output_dir, prefix, cyclic_type, chirality, ligand_chain = task
    array = chain_array(read_array(path), ligand_chain)
    if not pass_sequence_check(residue_names(array), cyclic_type):
        return "failed", path, ""
    if not pass_sidechain_atom_check(array):
        return "failed", path, ""
    if not pass_chirality_check(array, chirality):
        return "failed", path, ""
    out_path = output_path(path, input_dir, output_dir, prefix)
    copy_with_renamed_residues(path, out_path)
    return "passed", path, ""


def clean_one_safe(task):
    try:
        return clean_one(task)
    except Exception as exc:
        return "error", task[0], str(exc)


def run_tasks(tasks, num_processors):
    passed = failed = errors = 0
    if num_processors <= 1:
        iterator = (clean_one_safe(task) for task in tasks)
        for status, path, error in progress(iterator, total=len(tasks), desc="clean"):
            if status == "passed":
                passed += 1
            elif status == "failed":
                failed += 1
            else:
                errors += 1
                print(f"skip {path}: {error}")
        return passed, failed, errors

    with ProcessPoolExecutor(max_workers=num_processors) as executor:
        futures = [executor.submit(clean_one_safe, task) for task in tasks]
        for future in progress(as_completed(futures), total=len(futures), desc="clean"):
            status, path, error = future.result()
            if status == "passed":
                passed += 1
            elif status == "failed":
                failed += 1
            else:
                errors += 1
                print(f"skip {path}: {error}")
    return passed, failed, errors


def main():
    parser = argparse.ArgumentParser(description="Filter generated PDBs by sequence pattern and ligand-chain chirality.")
    parser.add_argument("-i", "--input", required=True, help="input directory of generated PDBs")
    parser.add_argument("-o", "--output", required=True, help="output directory for passing PDBs")
    parser.add_argument("--prefix", default="", help="optional output filename prefix, e.g. 1aho or 1aho_")
    parser.add_argument("--type", required=True, choices=["headtail", "disulf", "thioether", "isopep"])
    parser.add_argument("--chirality", required=True, choices=["L", "D"])
    parser.add_argument("--ligand_chain", required=True)
    parser.add_argument("-p", "--num_processors", type=int, default=1)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    paths = list(pdb_files(args.input))
    tasks = [
        (path, args.input, args.output, args.prefix, args.type, args.chirality, args.ligand_chain)
        for path in paths
    ]
    passed, failed, errors = run_tasks(tasks, max(1, args.num_processors))

    print(f"done: {passed}/{len(paths)} passed, {failed} failed, {errors} errors")


if __name__ == "__main__":
    main()
