#!/usr/bin/env python3
import argparse
import csv
import gzip
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
import warnings
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed


warnings.filterwarnings("ignore")
os.environ.update({
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
})

# PyRosetta must be initialized once per Python process. With ProcessPoolExecutor,
# each worker process will initialize itself on its first Rosetta calculation.
_PYROSETTA_INITIALIZED = False

DEFAULT_VINA = "vina"
DEFAULT_MGL_PYTHON = "auto"
DEFAULT_PREP_LIGAND = "prepare_ligand4.py"
DEFAULT_PREP_RECEPTOR = "prepare_receptor4.py"
DEFAULT_PYROSETTA_FLAGS = "-mute all -ignore_unrecognized_res true -load_PDB_components false"
DEFAULT_PLIP = "plip"
DEFAULT_ROSETTA_XML = os.path.join(os.path.dirname(__file__), "ref", "Rank", "RosettaRanking0109_order.xml")

INTERACTION_TYPES = [
    "hydrophobic_interactions",
    "hb_mainchain",
    "hb_sidechain",
    "salt_bridges",
    "pi_stacking",
    "cation_pi",
    "metal_complexes",
]

OUTPUT_COLUMNS = [
    "pdb_name",
    "absBSA",
    "relBSA",
    "rosetta_ddg",
    "rosetta_ddg_norepack",
    "vina score",
    "sc",
    "ec",
    "buried_Hbonds",
    "num(interaction)",
    "num(H_bonds)",
    "num(mainchain_Hbonds)",
    "hotspot_occupoed weighted",
]

ERROR_COLUMNS = ["pdb_name", "input_path", "errors"]


def pdb_name(path):
    name = os.path.basename(path)
    if name.endswith(".pdb.gz"):
        return name[:-7]
    return os.path.splitext(name)[0]


def progress_iter(iterable, **kwargs):
    try:
        from tqdm import tqdm
        return tqdm(iterable, **kwargs)
    except Exception:
        return iterable


def pdb_files(input_dir):
    files = []
    for root, _, names in os.walk(input_dir):
        for name in sorted(names):
            if name.lower().endswith((".pdb", ".pdb.gz")):
                files.append(os.path.join(root, name))
    return files


def copy_or_unzip_pdb(pdb_path, out_path):
    if pdb_path.endswith(".gz"):
        with gzip.open(pdb_path, "rb") as fin, open(out_path, "wb") as fout:
            shutil.copyfileobj(fin, fout)
    else:
        shutil.copy2(pdb_path, out_path)


def load_biopython():
    from Bio import PDB
    return PDB


def parse_chain_ids(value, arg_name="chain IDs"):
    """Parse one or multiple PDB chain IDs from CLI strings.

    Accepted forms:
      --receptor_chain_ids A
      --receptor_chain_ids A,B
      --receptor_chain_ids "A B"
    """
    if isinstance(value, (list, tuple)):
        raw = []
        for item in value:
            raw.extend(parse_chain_ids(item, arg_name))
        parts = raw
    else:
        text = str(value).strip()
        if not text:
            raise ValueError(f"{arg_name} is empty")
        parts = [x for x in re.split(r"[,;\s]+", text) if x]

    seen = set()
    chain_ids = []
    for chain_id in parts:
        if len(chain_id) != 1:
            raise ValueError(
                f"Invalid chain ID {chain_id!r} in {arg_name}; "
                "PDB chain IDs must be single characters. Use comma-separated IDs, e.g. A,B."
            )
        if chain_id not in seen:
            seen.add(chain_id)
            chain_ids.append(chain_id)
    if not chain_ids:
        raise ValueError(f"{arg_name} is empty")
    return chain_ids


def chain_ids_text(chain_ids):
    return ",".join(chain_ids)


def resolve_command(command):
    """Return an executable path if available on PATH; otherwise return command.

    Absolute paths are preserved. For environment-based installs, command names
    such as "vina", "plip", "pythonsh", and "prepare_ligand4.py" are resolved
    from the active conda environment.
    """
    if not command:
        return command
    if os.path.isabs(command) or os.path.sep in command:
        return command
    return shutil.which(command) or command


def command_exists(command):
    if not command:
        return False
    if os.path.isabs(command) or os.path.sep in command:
        return os.path.exists(command)
    return shutil.which(command) is not None


def find_prepare_script(script_name):
    """Resolve MGLTools prepare_*.py scripts robustly.

    Bioconda/legacy MGLTools installs do not always put prepare_ligand4.py
    and prepare_receptor4.py on PATH. In addition to PATH, search common
    locations under the active conda prefix.
    """
    if not script_name:
        return script_name
    if os.path.isabs(script_name) or os.path.sep in script_name:
        return script_name

    resolved = shutil.which(script_name)
    if resolved:
        return resolved

    conda_prefix = get_conda_prefix()
    if conda_prefix:
        candidates = [
            os.path.join(conda_prefix, "bin", script_name),
            os.path.join(conda_prefix, "MGLToolsPckgs", "AutoDockTools", "Utilities24", script_name),
            os.path.join(conda_prefix, "share", "mgltools", "MGLToolsPckgs", "AutoDockTools", "Utilities24", script_name),
            os.path.join(conda_prefix, "lib", "python2.7", "site-packages", "AutoDockTools", "Utilities24", script_name),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate

    return script_name


def get_conda_prefix():
    """Return the active conda prefix if available."""
    return os.environ.get("CONDA_PREFIX", "").strip()


def find_mgl_python_runner(python_runner="auto"):
    """Resolve the Python executable used for MGLTools scripts.

    MGLTools from conda/bioconda is Python-2 based. In environments where
    $CONDA_PREFIX/bin/python has been relinked to Python 3 for PyRosetta,
    directly executing prepare_ligand4.py may use the wrong interpreter.

    Resolution order for --mgl_python auto:
      1. $MGLTOOLS_PYTHON, if set
      2. $CONDA_PREFIX/bin/python2.7, if present
      3. python2.7 on PATH
      4. pythonsh on PATH
      5. pythonsh literal fallback
    """
    runner = (python_runner or "").strip()
    if runner.lower() in {"", "auto"}:
        env_runner = os.environ.get("MGLTOOLS_PYTHON", "").strip()
        if env_runner:
            return env_runner

        conda_prefix = get_conda_prefix()
        if conda_prefix:
            candidate = os.path.join(conda_prefix, "bin", "python2.7")
            if os.path.exists(candidate):
                return candidate

        for candidate in ("python2.7", "pythonsh"):
            resolved = shutil.which(candidate)
            if resolved:
                return resolved
        return "pythonsh"

    if runner.lower() in {"none", "direct", "false", "0"}:
        return "direct"
    return resolve_command(runner)


def build_prepare_cmd(python_runner, prepare_script, *args):
    """Build a PDBQT preparation command.

    Default behavior is --mgl_python auto, which explicitly uses the Python-2.7
    interpreter from the active conda environment when it exists. This avoids
    accidental use of $CONDA_PREFIX/bin/python after it has been relinked to
    Python 3 for PyRosetta.
    """
    script = find_prepare_script(prepare_script)
    runner = find_mgl_python_runner(python_runner)
    if runner == "direct":
        return [script, *args]
    return [runner, script, *args]


def warn_missing_runtime_tools(paths):
    warnings_to_print = []
    for label, key in (("AutoDock Vina", "vina"), ("PLIP", "plip")):
        if not command_exists(paths[key]):
            warnings_to_print.append(
                f"{label} command not found on PATH: {paths[key]!r}; related metrics will fail."
            )

    mgl_runner = find_mgl_python_runner(paths.get("mgl_python"))
    if mgl_runner != "direct" and not command_exists(mgl_runner):
        warnings_to_print.append(
            f"MGLTools Python-2 runner not found: {mgl_runner!r}. "
            "Set --mgl_python /path/to/python2.7 or export MGLTOOLS_PYTHON=/path/to/python2.7."
        )
    elif mgl_runner != "direct":
        print(f"[info] MGLTools scripts will be run with: {mgl_runner}")

    for label, key in (("prepare_ligand4.py", "prep_ligand"), ("prepare_receptor4.py", "prep_receptor")):
        resolved_script = find_prepare_script(paths[key])
        if not os.path.exists(resolved_script) and shutil.which(resolved_script) is None:
            warnings_to_print.append(
                f"{label} not found: {paths[key]!r}; Vina PDBQT preparation will fail. "
                "Set --prepare_ligand/--prepare_receptor to the MGLTools Utilities24 script path."
            )
        else:
            print(f"[info] {label} resolved to: {resolved_script}")

    if not command_exists("apbs"):
        warnings_to_print.append(
            "APBS command not found on PATH. PLIP may print 'apbs: not found'; "
            "install it with conda-forge::apbs if you need APBS-dependent PLIP outputs."
        )

    for msg in warnings_to_print:
        print(f"[warning] {msg}")


def line_chain_id(line):
    return line[21].strip()


def get_pdb_chain_ids(pdb_path):
    chains = []
    seen = set()
    with open(pdb_path) as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            chain_id = line_chain_id(line)
            if chain_id not in seen:
                seen.add(chain_id)
                chains.append(chain_id)
    return chains


def require_chains_in_pdb(pdb_path, chain_ids, context="input PDB"):
    available = set(get_pdb_chain_ids(pdb_path))
    missing = [chain_id for chain_id in chain_ids if chain_id not in available]
    if missing:
        raise ValueError(
            f"{context}: missing chain(s) {chain_ids_text(missing)}; "
            f"available chain(s): {chain_ids_text(sorted(available)) or 'None'}"
        )


def pdb_residue_key(line):
    """Return a residue key preserving PDB chain/residue identity."""
    return (line_chain_id(line), line[22:26], line[26:27])


def pdb_atom_coord(line):
    """Parse XYZ coordinates from a PDB ATOM/HETATM line."""
    return (float(line[30:38]), float(line[38:46]), float(line[46:54]))


def within_cutoff(coord, ref_coords, cutoff_sq):
    x, y, z = coord
    for rx, ry, rz in ref_coords:
        dx = x - rx
        dy = y - ry
        dz = z - rz
        if dx * dx + dy * dy + dz * dz <= cutoff_sq:
            return True
    return False


def write_plip_interface_pdb(input_pdb, output_pdb, full_chain_ids, trim_chain_ids, cutoff=20.0):
    """Write a local-interface PDB for PLIP.

    Chains in full_chain_ids are kept completely, while residues in trim_chain_ids
    are retained only if any atom is within cutoff Å of any atom in full_chain_ids.
    This is intended for PLIP-only analysis, where the interaction search is local
    and does not require the complete global protein structure.
    """
    full_chain_ids = parse_chain_ids(full_chain_ids, "PLIP full chain IDs")
    trim_chain_ids = parse_chain_ids(trim_chain_ids, "PLIP trimmed chain IDs")
    full_set = set(full_chain_ids)
    trim_set = set(trim_chain_ids) - full_set
    cutoff = float(cutoff)
    if cutoff <= 0:
        shutil.copy2(input_pdb, output_pdb)
        return

    with open(input_pdb) as handle:
        atom_lines = [line for line in handle if line.startswith(("ATOM", "HETATM"))]

    ref_coords = []
    for line in atom_lines:
        if line_chain_id(line) in full_set:
            try:
                ref_coords.append(pdb_atom_coord(line))
            except Exception:
                continue
    if not ref_coords:
        raise ValueError(
            f"PLIP trimming reference chain(s) {chain_ids_text(full_chain_ids)} have no atoms in {input_pdb}"
        )

    cutoff_sq = cutoff * cutoff
    keep_residues = set()
    for line in atom_lines:
        chain_id = line_chain_id(line)
        if chain_id not in trim_set:
            continue
        try:
            if within_cutoff(pdb_atom_coord(line), ref_coords, cutoff_sq):
                keep_residues.add(pdb_residue_key(line))
        except Exception:
            continue

    chain_order = []
    for chain_id in list(trim_chain_ids) + list(full_chain_ids):
        if chain_id not in chain_order:
            chain_order.append(chain_id)

    lines_by_chain = {chain_id: [] for chain_id in chain_order}
    for line in atom_lines:
        chain_id = line_chain_id(line)
        if chain_id in full_set:
            lines_by_chain.setdefault(chain_id, []).append(line)
        elif chain_id in trim_set and pdb_residue_key(line) in keep_residues:
            lines_by_chain.setdefault(chain_id, []).append(line)

    with open(output_pdb, "w") as fout:
        serial = 1
        for chain_id in chain_order:
            wrote = False
            last_atom = None
            for line in lines_by_chain.get(chain_id, []):
                fout.write(line[:6] + f"{serial:5d}" + line[11:])
                serial += 1
                wrote = True
                last_atom = line
            if wrote:
                fout.write(f"TER   {serial:5d}      {last_atom[17:20]} {chain_id:1s}{last_atom[22:27]}\n")
                serial += 1
        fout.write("END\n")


def filter_existing_chain_ids_in_pdb(pdb_path, chain_ids):
    """Return chain IDs that are present in a PDB file, preserving input order."""
    requested = parse_chain_ids(chain_ids, "chain IDs")
    available = set(get_pdb_chain_ids(pdb_path))
    return [chain_id for chain_id in requested if chain_id in available]


def calculate_bsa(pdb_path, receptor_chain_ids, ligand_chain_ids):
    """Calculate ligand BSA against the selected receptor/ligand chains only."""
    import freesasa

    receptor_chain_ids = parse_chain_ids(receptor_chain_ids, "receptor chain IDs")
    ligand_chain_ids = parse_chain_ids(ligand_chain_ids, "ligand chain IDs")

    local_tmp_path = None
    complex_tmp_path = None
    ligand_tmp_path = None
    try:
        source_pdb = pdb_path
        if pdb_path.endswith(".gz"):
            local_tmp = tempfile.NamedTemporaryFile(suffix=".pdb", delete=False)
            local_tmp_path = local_tmp.name
            local_tmp.close()
            copy_or_unzip_pdb(pdb_path, local_tmp_path)
            source_pdb = local_tmp_path

        complex_tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", delete=False)
        complex_tmp_path = complex_tmp.name
        complex_tmp.close()
        write_ordered_chain_pdb(source_pdb, complex_tmp_path, receptor_chain_ids, ligand_chain_ids)

        struct_complex = freesasa.Structure(complex_tmp_path)
        result_complex = freesasa.calc(struct_complex)
        selections = [f"lig{i}, chain {chain_id}" for i, chain_id in enumerate(ligand_chain_ids)]
        selected = freesasa.selectArea(selections, struct_complex, result_complex)
        sasa_complex = sum(float(value) for value in selected.values())

        ligand_set = set(ligand_chain_ids)
        ligand_tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", delete=False)
        ligand_tmp_path = ligand_tmp.name
        with open(complex_tmp_path) as handle:
            for line in handle:
                if line.startswith(("ATOM", "HETATM")) and line_chain_id(line) in ligand_set:
                    ligand_tmp.write(line)
        ligand_tmp.write("END\n")
        ligand_tmp.close()

        sasa_isolated = freesasa.calc(freesasa.Structure(ligand_tmp_path)).totalArea()
        abs_bsa = sasa_isolated - sasa_complex
        rel_bsa = abs_bsa / sasa_isolated if sasa_isolated > 0 else 0.0
        return round(abs_bsa, 4), round(rel_bsa, 4)
    finally:
        for tmp_path in (ligand_tmp_path, complex_tmp_path, local_tmp_path):
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)


def run_plip(plip_path, pdb_path, peptide_chain_ids, tmp_dir, timeout=None):
    peptide_chain_ids = parse_chain_ids(peptide_chain_ids, "PLIP peptide chain IDs")
    work_id = f"{pdb_name(pdb_path)}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    temp_pdb = os.path.join(tmp_dir, f"{work_id}.pdb")
    copy_or_unzip_pdb(pdb_path, temp_pdb)
    out_dir = os.path.join(tmp_dir, work_id)
    cmd = [
        resolve_command(plip_path),
        "-f", temp_pdb,
        "--peptides", chain_ids_text(peptide_chain_ids),
        "-x",
        "-o", out_dir,
        "--quiet",
        "--maxthreads", "1",
    ]
    try:
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"PLIP timeout after {timeout:g}s for peptide chain(s) {chain_ids_text(peptide_chain_ids)}"
        )
    xml_path = os.path.join(out_dir, "report.xml")
    if result.returncode != 0 and not os.path.exists(xml_path):
        message = result.stderr.strip().splitlines() or result.stdout.strip().splitlines() or ["PLIP failed"]
        raise RuntimeError(message[0])
    if not os.path.exists(xml_path):
        raise RuntimeError(
            f"PLIP did not create report.xml for peptide chain(s) {chain_ids_text(peptide_chain_ids)}"
        )
    return xml_path


def xml_node_reschain(node):
    """Return PLIP's partner residue chain ID for an interaction node."""
    value = node.findtext("reschain")
    return value.strip() if value else ""


def plip_partner_allowed(node, allowed_reschains=None):
    """Check whether a PLIP interaction should be counted.

    In PLIP peptide mode, the reported reschain is the non-peptide partner
    residue chain.  When a local PDB contains several nearby chains, this
    filter prevents peptide--peptide or receptor--receptor contacts from being
    counted as the intended receptor--ligand interface.
    """
    if allowed_reschains is None:
        return True
    allowed = set(parse_chain_ids(allowed_reschains, "allowed PLIP partner chain IDs"))
    return xml_node_reschain(node) in allowed


def count_plip_interactions(xml_file, allowed_reschains=None):
    counts = {key: 0 for key in INTERACTION_TYPES}
    if not os.path.exists(xml_file):
        return counts

    tree = ET.parse(xml_file)
    root = tree.getroot()
    for site in root.findall(".//bindingsite"):
        interactions = site.find("interactions")
        if interactions is None:
            continue

        hydro = interactions.find("hydrophobic_interactions")
        if hydro is not None:
            for node in hydro.findall("hydrophobic_interaction"):
                if plip_partner_allowed(node, allowed_reschains):
                    counts["hydrophobic_interactions"] += 1

        hb_nodes = interactions.find("hydrogen_bonds")
        if hb_nodes is not None:
            for hb in hb_nodes.findall("hydrogen_bond"):
                if not plip_partner_allowed(hb, allowed_reschains):
                    continue
                sidechain = hb.find("sidechain")
                if sidechain is not None and sidechain.text == "False":
                    counts["hb_mainchain"] += 1
                else:
                    counts["hb_sidechain"] += 1

        salt = interactions.find("salt_bridges")
        if salt is not None:
            for node in salt.findall("salt_bridge"):
                if plip_partner_allowed(node, allowed_reschains):
                    counts["salt_bridges"] += 1

        pi = interactions.find("pi_stacks")
        if pi is not None:
            for node in pi.findall("pi_stack"):
                if plip_partner_allowed(node, allowed_reschains):
                    counts["pi_stacking"] += 1

        cation = interactions.find("pi_cation_interactions")
        if cation is not None:
            for node in cation.findall("pi_cation_interaction"):
                if plip_partner_allowed(node, allowed_reschains):
                    counts["cation_pi"] += 1

        metal = interactions.find("metal_complexes")
        if metal is not None:
            for node in metal.findall("metal_complex"):
                if plip_partner_allowed(node, allowed_reschains):
                    counts["metal_complexes"] += 1
    return counts


def extract_hotspot_residue_interactions(xml_file, allowed_reschains=None):
    residue_map = {}
    if not os.path.exists(xml_file):
        return residue_map

    allowed = None
    if allowed_reschains is not None:
        allowed = set(parse_chain_ids(allowed_reschains, "allowed hotspot receptor chain IDs"))

    def ensure(key):
        if key not in residue_map:
            residue_map[key] = {kind: 0 for kind in INTERACTION_TYPES}
        return residue_map[key]

    def res_key(node):
        resnr = node.findtext("resnr")
        restype = node.findtext("restype")
        reschain = node.findtext("reschain")
        if resnr is None or restype is None or reschain is None:
            return None
        reschain = reschain.strip()
        if allowed is not None and reschain not in allowed:
            return None
        return f"{reschain}:{resnr}:{restype}"

    tree = ET.parse(xml_file)
    root = tree.getroot()
    for site in root.findall(".//bindingsite"):
        interactions = site.find("interactions")
        if interactions is None:
            continue

        mapping = [
            ("hydrophobic_interactions", "hydrophobic_interaction", "hydrophobic_interactions"),
            ("salt_bridges", "salt_bridge", "salt_bridges"),
            ("pi_stacks", "pi_stack", "pi_stacking"),
            ("pi_cation_interactions", "pi_cation_interaction", "cation_pi"),
            ("metal_complexes", "metal_complex", "metal_complexes"),
        ]
        for parent_tag, child_tag, out_key in mapping:
            nodes = interactions.find(parent_tag)
            if nodes is None:
                continue
            for node in nodes.findall(child_tag):
                key = res_key(node)
                if key:
                    ensure(key)[out_key] += 1

        hb_nodes = interactions.find("hydrogen_bonds")
        if hb_nodes is not None:
            for hb in hb_nodes.findall("hydrogen_bond"):
                key = res_key(hb)
                if not key:
                    continue
                sidechain = hb.find("sidechain")
                if sidechain is not None and sidechain.text == "False":
                    ensure(key)["hb_mainchain"] += 1
                else:
                    ensure(key)["hb_sidechain"] += 1
    return residue_map


def sum_counts(counts):
    return sum(int(counts.get(kind, 0)) for kind in INTERACTION_TYPES)


def add_interaction_counts(total_counts, counts):
    """Add PLIP interaction counts into total_counts in place."""
    for kind in INTERACTION_TYPES:
        total_counts[kind] = int(total_counts.get(kind, 0)) + int(counts.get(kind, 0))
    return total_counts


def merge_residue_interaction_maps(total_map, residue_map):
    """Merge hotspot residue interaction maps in place."""
    for residue, counts in (residue_map or {}).items():
        total_counts = total_map.setdefault(residue, {kind: 0 for kind in INTERACTION_TYPES})
        add_interaction_counts(total_counts, counts)
    return total_map


def count_plip_interactions_for_chains(
    plip_path, pdb_path, peptide_chain_ids, tmp_dir, mode="combined", timeout=None,
    allowed_partner_chain_ids=None,
):
    """Run PLIP for peptide chain IDs and return summed interaction counts.

    mode="combined" runs one PLIP call with --peptides A,C. This is faster and
    should be used by default. mode="per_chain" mirrors the standalone backbone
    script by running one PLIP call per chain and summing counts.
    """
    peptide_chain_ids = parse_chain_ids(peptide_chain_ids, "PLIP peptide chain IDs")
    peptide_chain_ids = filter_existing_chain_ids_in_pdb(pdb_path, peptide_chain_ids)
    total = {kind: 0 for kind in INTERACTION_TYPES}
    if not peptide_chain_ids:
        return total

    if mode == "combined":
        xml_file = run_plip(plip_path, pdb_path, peptide_chain_ids, tmp_dir, timeout=timeout)
        add_interaction_counts(total, count_plip_interactions(xml_file, allowed_reschains=allowed_partner_chain_ids))
        return total

    if mode != "per_chain":
        raise ValueError(f"unsupported PLIP mode: {mode}")

    for chain_id in peptide_chain_ids:
        xml_file = run_plip(plip_path, pdb_path, [chain_id], tmp_dir, timeout=timeout)
        add_interaction_counts(total, count_plip_interactions(xml_file, allowed_reschains=allowed_partner_chain_ids))
    return total


def extract_hotspot_interactions_for_chains(
    plip_path, pdb_path, peptide_chain_ids, tmp_dir, mode="combined", timeout=None,
    allowed_receptor_chain_ids=None,
):
    """Run PLIP for ligand/design peptide chains and merge hotspot maps."""
    peptide_chain_ids = parse_chain_ids(peptide_chain_ids, "PLIP peptide chain IDs")
    peptide_chain_ids = filter_existing_chain_ids_in_pdb(pdb_path, peptide_chain_ids)
    merged = {}
    if not peptide_chain_ids:
        return merged

    if mode == "combined":
        xml_file = run_plip(plip_path, pdb_path, peptide_chain_ids, tmp_dir, timeout=timeout)
        merge_residue_interaction_maps(
            merged, extract_hotspot_residue_interactions(xml_file, allowed_reschains=allowed_receptor_chain_ids)
        )
        return merged

    if mode != "per_chain":
        raise ValueError(f"unsupported PLIP mode: {mode}")

    for chain_id in peptide_chain_ids:
        xml_file = run_plip(plip_path, pdb_path, [chain_id], tmp_dir, timeout=timeout)
        merge_residue_interaction_maps(
            merged, extract_hotspot_residue_interactions(xml_file, allowed_reschains=allowed_receptor_chain_ids)
        )
    return merged


def compute_hotspot_weighted_scores(results, topk):
    global_totals = {}
    global_type_counts = {}
    for result in results:
        for residue, counts in result.get("_hotspot_residue_interactions", {}).items():
            total = sum_counts(counts)
            if total <= 0:
                continue
            global_totals[residue] = global_totals.get(residue, 0) + total
            global_type_counts.setdefault(residue, {kind: 0 for kind in INTERACTION_TYPES})
            for kind in INTERACTION_TYPES:
                global_type_counts[residue][kind] += int(counts.get(kind, 0))

    top_residues = [residue for residue, _ in sorted(global_totals.items(), key=lambda item: item[1], reverse=True)[:topk]]
    top_set = set(top_residues)
    if not top_set:
        return {result["_input_path"]: 0.0 for result in results}

    per_residue_ratios = {}
    for residue in top_set:
        counts = global_type_counts.get(residue, {})
        total = sum_counts(counts)
        per_residue_ratios[residue] = {
            kind: (counts.get(kind, 0) / total) if total > 0 else 0.0
            for kind in INTERACTION_TYPES
        }

    scores = {}
    denom = len(top_set)
    for result in results:
        weighted_hits = 0.0
        rmap = result.get("_hotspot_residue_interactions", {})
        for residue in set(rmap).intersection(top_set):
            current_types = [kind for kind in INTERACTION_TYPES if int(rmap[residue].get(kind, 0)) > 0]
            weights = per_residue_ratios.get(residue, {})
            weighted_hits += min(1.0, sum(float(weights.get(kind, 0.0)) for kind in current_types))
        scores[result["_input_path"]] = round(100.0 * weighted_hits / denom, 4)
    return scores


def is_valid_pdbqt(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    with open(path) as handle:
        first = handle.readline()
    return any(first.startswith(tag) for tag in ("REMARK", "ROOT", "ATOM", "HETATM", "MODEL"))


def pdbqt_record_tag(line):
    """Return the PDBQT record tag used by Vina's parser.

    PDBQT ligand records include tags longer than six characters, such as
    ENDROOT, ENDBRANCH, and TORSDOF. Therefore we must parse the first
    whitespace-delimited token rather than line[:6].
    """
    text = str(line or "").strip()
    return text.split(None, 1)[0] if text else ""


def sanitize_pdbqt_file(path, mode):
    """Remove PDBQT records commonly emitted by MGLTools but rejected by Vina.

    Vina is stricter for ligand PDBQT than receptor PDBQT. In particular,
    top-level ATOM/HETATM records in a ligand file can trigger "Unknown or
    inappropriate tag found in flex residue or ligand" unless they are wrapped
    in a ROOT/ENDROOT torsion tree. This function only removes records; the
    torsion-tree wrapping is handled by ensure_ligand_pdbqt_torsion_tree().
    """
    if not path or not os.path.exists(path):
        return []

    mode = str(mode).lower()
    if mode == "ligand":
        allowed = {
            "REMARK", "ROOT", "ENDROOT", "BRANCH", "ENDBRANCH",
            "TORSDOF", "ATOM", "HETATM",
        }
    else:
        allowed = {"REMARK", "ATOM", "HETATM"}

    kept = []
    removed = []
    with open(path) as handle:
        for line in handle:
            if not line.strip():
                continue
            tag = pdbqt_record_tag(line)
            if tag in allowed:
                kept.append(line)
            else:
                removed.append(tag or line.strip().split()[0])

    if kept:
        with open(path, "w") as handle:
            handle.writelines(kept)

    seen = set()
    unique = []
    for tag in removed:
        if tag not in seen:
            seen.add(tag)
            unique.append(tag)
    return unique


def ensure_ligand_pdbqt_torsion_tree(path):
    """Wrap receptor-style ligand PDBQT atoms into a rigid ROOT tree.

    prepare_ligand4.py sometimes produces peptide-like ligand PDBQT files with
    only ATOM/HETATM records, or the fallback prepare_receptor4.py produces a
    receptor-style PDBQT. Vina parses ligand files as torsion trees, so this
    converts such rigid ligand files into:
        REMARK ...
        ROOT
        ATOM/HETATM ...
        ENDROOT
        TORSDOF 0
    Returns True if the file was rewritten.
    """
    if not path or not os.path.exists(path):
        return False

    with open(path) as handle:
        lines = [line for line in handle if line.strip()]
    tags = [pdbqt_record_tag(line) for line in lines]
    if "ROOT" in tags:
        return False

    remark_lines = [line for line in lines if pdbqt_record_tag(line) == "REMARK"]
    atom_lines = [line for line in lines if pdbqt_record_tag(line) in {"ATOM", "HETATM"}]
    if not atom_lines:
        return False

    with open(path, "w") as handle:
        handle.writelines(remark_lines)
        handle.write("ROOT\n")
        handle.writelines(atom_lines)
        handle.write("ENDROOT\n")
        handle.write("TORSDOF 0\n")
    return True


def summarize_pdbqt_tags(path, mode):
    """Return a compact tag summary to help diagnose remaining Vina failures."""
    if not path or not os.path.exists(path):
        return "missing"
    tags = []
    with open(path) as handle:
        for line in handle:
            if line.strip():
                tags.append(pdbqt_record_tag(line))
    if not tags:
        return "empty"
    counts = {}
    for tag in tags:
        counts[tag] = counts.get(tag, 0) + 1
    return ",".join(f"{k}:{counts[k]}" for k in sorted(counts))


def first_nonempty_line(text):
    for line in str(text or "").splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def try_run_mgl_tool(cmd, output_path):
    """Run an MGLTools preparation command and return (ok, diagnostic)."""
    last_error = ""
    for _ in range(2):
        try:
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            last_error = result.stderr.strip() or result.stdout.strip()
        except FileNotFoundError as exc:
            last_error = str(exc)
            break
        if is_valid_pdbqt(output_path):
            return True, ""
        time.sleep(0.5)
    return False, first_nonempty_line(last_error) or "no valid pdbqt was produced"


def run_mgl_tool(cmd, output_path):
    ok, error = try_run_mgl_tool(cmd, output_path)
    if not ok:
        raise RuntimeError(error)
    return True


def compute_vina_box_from_chains(chains, padding=8.0, min_size=18.0):
    coords = [atom.get_coord() for chain in chains for atom in chain.get_atoms()]
    if not coords:
        raise ValueError("ligand chain(s) have no atoms")
    mins = [min(coord[i] for coord in coords) for i in range(3)]
    maxs = [max(coord[i] for coord in coords) for i in range(3)]
    center = [(mins[i] + maxs[i]) / 2.0 for i in range(3)]
    size = [max((maxs[i] - mins[i]) + 2.0 * padding, min_size) for i in range(3)]
    return center + size


def get_chains(model, chain_ids):
    chain_ids = parse_chain_ids(chain_ids, "chain IDs")
    chain_map = {chain.id: chain for chain in model.get_chains()}
    missing = [chain_id for chain_id in chain_ids if chain_id not in chain_map]
    if missing:
        raise ValueError(
            f"missing chain(s) {chain_ids_text(missing)}; "
            f"available chain(s): {chain_ids_text(sorted(chain_map)) or 'None'}"
        )
    return [chain_map[chain_id] for chain_id in chain_ids]


def save_chains(chains, path, name):
    PDB = load_biopython()
    structure = PDB.Structure.Structure(name)
    model = PDB.Model.Model(0)
    structure.add(model)
    for chain in chains:
        model.add(chain.copy())
    writer = PDB.PDBIO()
    writer.set_structure(structure)
    writer.save(path)


def calculate_vina_score(pdb_path, receptor_chain_ids, ligand_chain_ids, paths):
    receptor_chain_ids = parse_chain_ids(receptor_chain_ids, "receptor chain IDs")
    ligand_chain_ids = parse_chain_ids(ligand_chain_ids, "ligand chain IDs")

    PDB = load_biopython()
    with tempfile.TemporaryDirectory(prefix="rank_vina_") as tmp_dir:
        base = pdb_name(pdb_path)
        local_pdb = os.path.join(tmp_dir, f"{base}.pdb")
        copy_or_unzip_pdb(pdb_path, local_pdb)

        parser = PDB.PDBParser(QUIET=True)
        structure = parser.get_structure(base, local_pdb)
        model = next(structure.get_models())
        rec_chains = get_chains(model, receptor_chain_ids)
        lig_chains = get_chains(model, ligand_chain_ids)

        rec_pdb = os.path.join(tmp_dir, f"{base}_R.pdb")
        lig_pdb = os.path.join(tmp_dir, f"{base}_L.pdb")
        rec_pdbqt = os.path.join(tmp_dir, f"{base}_R.pdbqt")
        lig_pdbqt = os.path.join(tmp_dir, f"{base}_L.pdbqt")
        save_chains(rec_chains, rec_pdb, base)
        save_chains(lig_chains, lig_pdb, base)

        ok_rec, rec_err = try_run_mgl_tool(
            build_prepare_cmd(paths["mgl_python"], paths["prep_receptor"], "-r", rec_pdb, "-o", rec_pdbqt, "-A", "checkhydrogens"),
            rec_pdbqt,
        )
        if not ok_rec:
            raise RuntimeError(f"prepare_receptor failed: {rec_err}")

        ok_lig, lig_err = try_run_mgl_tool(
            build_prepare_cmd(paths["mgl_python"], paths["prep_ligand"], "-l", lig_pdb, "-o", lig_pdbqt, "-A", "checkhydrogens"),
            lig_pdbqt,
        )
        if not ok_lig:
            ok_lig_fallback, lig_fallback_err = try_run_mgl_tool(
                build_prepare_cmd(paths["mgl_python"], paths["prep_receptor"], "-r", lig_pdb, "-o", lig_pdbqt, "-A", "checkhydrogens"),
                lig_pdbqt,
            )
            if not ok_lig_fallback:
                raise RuntimeError(
                    "prepare_ligand failed: "
                    f"prepare_ligand4.py: {lig_err}; fallback prepare_receptor4.py: {lig_fallback_err}"
                )

        rec_removed_tags = sanitize_pdbqt_file(rec_pdbqt, "receptor")
        lig_removed_tags = sanitize_pdbqt_file(lig_pdbqt, "ligand")
        lig_wrapped_root = ensure_ligand_pdbqt_torsion_tree(lig_pdbqt)

        cx, cy, cz, sx, sy, sz = compute_vina_box_from_chains(lig_chains)
        cmd = [
            resolve_command(paths["vina"]),
            "--receptor", rec_pdbqt,
            "--ligand", lig_pdbqt,
            "--cpu", "1",
            "--local_only",
            "--center_x", f"{cx:.3f}",
            "--center_y", f"{cy:.3f}",
            "--center_z", f"{cz:.3f}",
            "--size_x", f"{sx:.3f}",
            "--size_y", f"{sy:.3f}",
            "--size_z", f"{sz:.3f}",
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            # If local_only fails for a rigid peptide-like ligand, try score_only
            # before reporting the failure. Both modes use the same PDBQT files.
            score_only_cmd = [x for x in cmd if x != "--local_only"]
            score_only_cmd.insert(score_only_cmd.index("--center_x"), "--score_only")
            score_result = subprocess.run(score_only_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if score_result.returncode == 0:
                result = score_result
            else:
                message = (result.stderr.strip().splitlines() or result.stdout.strip().splitlines() or ["vina failed"])[0]
                score_message = (score_result.stderr.strip().splitlines() or score_result.stdout.strip().splitlines() or [""])[0]
                diag = []
                if rec_removed_tags:
                    diag.append("removed receptor PDBQT tags=" + ",".join(rec_removed_tags))
                if lig_removed_tags:
                    diag.append("removed ligand PDBQT tags=" + ",".join(lig_removed_tags))
                if lig_wrapped_root:
                    diag.append("ligand PDBQT wrapped as ROOT/ENDROOT/TORSDOF 0")
                if score_message:
                    diag.append("score_only also failed=" + score_message)
                diag.append("receptor tags=" + summarize_pdbqt_tags(rec_pdbqt, "receptor"))
                diag.append("ligand tags=" + summarize_pdbqt_tags(lig_pdbqt, "ligand"))
                raise RuntimeError(message + " | " + "; ".join(diag))

        vina_patterns = [
            r"Affinity:\s+([-+]?\d+(?:\.\d+)?)",
            r"Estimated Free Energy of Binding\s*:\s*([-+]?\d+(?:\.\d+)?)",
        ]
        for pattern in vina_patterns:
            match = re.search(pattern, result.stdout)
            if match:
                return float(match.group(1))
        for line in result.stdout.splitlines():
            if re.match(r"^\s*1\s+[-+]?\d", line):
                return float(line.split()[1])
        raise RuntimeError("vina score not found; first stdout line: " + (first_nonempty_line(result.stdout) or "<empty>"))


def write_ordered_chain_pdb(input_pdb, output_pdb, receptor_chain_ids, ligand_chain_ids):
    """Write selected receptor and ligand chains, in the user-specified order.

    The original PDB chain IDs are preserved, so RosettaScripts Chain selectors can
    use the explicit chain IDs passed in the command line.
    """
    receptor_chain_ids = parse_chain_ids(receptor_chain_ids, "receptor chain IDs")
    ligand_chain_ids = parse_chain_ids(ligand_chain_ids, "ligand chain IDs")
    chain_order = receptor_chain_ids + ligand_chain_ids
    overlap = set(receptor_chain_ids).intersection(ligand_chain_ids)
    if overlap:
        raise ValueError(f"chain(s) cannot be both receptor and ligand: {chain_ids_text(sorted(overlap))}")

    with open(input_pdb) as fin:
        lines = [line for line in fin if line.startswith(("ATOM", "HETATM"))]

    available = {line_chain_id(line) for line in lines}
    missing = [chain_id for chain_id in chain_order if chain_id not in available]
    if missing:
        raise ValueError(
            f"missing chain(s) {chain_ids_text(missing)} in {input_pdb}; "
            f"available chain(s): {chain_ids_text(sorted(available)) or 'None'}"
        )

    with open(output_pdb, "w") as fout:
        serial = 1
        for chain_id in chain_order:
            wrote = False
            last_atom = None
            for line in lines:
                if line_chain_id(line) != chain_id:
                    continue
                fout.write(line[:6] + f"{serial:5d}" + line[11:])
                serial += 1
                wrote = True
                last_atom = line
            if wrote:
                fout.write(f"TER   {serial:5d}      {last_atom[17:20]} {chain_id:1s}{last_atom[22:27]}\n")
                serial += 1
        fout.write("END\n")


def patch_rosetta_xml_chain_selectors(xml_path, output_xml_path, receptor_chain_ids, ligand_chain_ids):
    """Patch RosettaScripts Chain selectors to use explicit PDB chain IDs."""
    receptor_chain_ids = parse_chain_ids(receptor_chain_ids, "receptor chain IDs")
    ligand_chain_ids = parse_chain_ids(ligand_chain_ids, "ligand chain IDs")

    tree = ET.parse(xml_path)
    root = tree.getroot()
    found_receptor = False
    found_ligand = False

    for node in root.findall(".//Chain"):
        name = node.attrib.get("name")
        if name == "ReceptorChain":
            node.set("chains", chain_ids_text(receptor_chain_ids))
            found_receptor = True
        elif name == "LigandChain":
            node.set("chains", chain_ids_text(ligand_chain_ids))
            found_ligand = True

    if not found_receptor or not found_ligand:
        raise ValueError(
            "Rosetta XML must contain Chain selectors named "
            "'ReceptorChain' and 'LigandChain'"
        )

    tree.write(output_xml_path, encoding="unicode")


def flatten_json(obj, out=None):
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, (dict, list)):
                flatten_json(value, out)
            else:
                out[key] = value
    elif isinstance(obj, list):
        for value in obj:
            flatten_json(value, out)
    return out


def read_rosetta_scorefile(scorefile):
    records = []
    if not os.path.exists(scorefile):
        return {}
    with open(scorefile) as handle:
        text = handle.read().strip()
    if not text:
        return {}

    try:
        parsed = json.loads(text)
        records.append(flatten_json(parsed))
    except Exception:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(flatten_json(json.loads(line)))
            except Exception:
                continue

    if not records:
        return {}
    return records[-1]


def to_python_scalar(value):
    """Convert PyRosetta/C++ wrapped values to pickle-safe Python scalars."""
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    try:
        return float(value)
    except Exception:
        pass
    try:
        return int(value)
    except Exception:
        pass
    # Do not return PyRosetta std::map or other wrapped objects to the parent
    # process. They are not pickleable under ProcessPoolExecutor.
    return str(value)




def extract_avg_metric(value):
    """Return avg from Rosetta map-like SimpleMetric output.

    ElectrostaticComplementarityMetric commonly returns a C++ map printed like
    map_std_string_double{avg: 0.742768, p: 0.803099, s: 0.682438}. For the
    CSV we keep only avg.
    """
    if value is None or value == "":
        return ""
    if isinstance(value, (int, float)):
        return float(value)

    try:
        for getter_name in ("get", "at"):
            getter = getattr(value, getter_name, None)
            if getter is not None:
                try:
                    return float(getter("avg"))
                except Exception:
                    pass
        try:
            return float(value["avg"])
        except Exception:
            pass
        try:
            for k, v in value.items():
                if str(k) == "avg":
                    return float(v)
        except Exception:
            pass
    except Exception:
        pass

    text = str(value)
    match = re.search(r"(?:^|[,{\s])avg\s*:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", text)
    if match:
        return float(match.group(1))
    try:
        return float(text)
    except Exception:
        return text

def make_pickle_safe(obj):
    """Recursively remove non-pickleable PyRosetta wrapper objects."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): make_pickle_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_pickle_safe(v) for v in obj]
    return to_python_scalar(obj)


def metric_value(record, names):
    for name in names:
        if name in record:
            return to_python_scalar(record[name])
    for key, value in record.items():
        for name in names:
            if str(key).endswith(name):
                return to_python_scalar(value)
    return ""


def init_pyrosetta_once(flags):
    """Initialize PyRosetta once in the current process."""
    global _PYROSETTA_INITIALIZED
    if _PYROSETTA_INITIALIZED:
        return

    import pyrosetta

    pyrosetta.init(flags)
    _PYROSETTA_INITIALIZED = True


def flatten_mapping(obj, out=None):
    """Convert nested PyRosetta score/cache mappings into a flat dict."""
    if out is None:
        out = {}
    try:
        items = obj.items()
    except Exception:
        return out
    for key, value in items:
        key = str(key)
        if hasattr(value, "items"):
            flatten_mapping(value, out)
        else:
            out[key] = value
    return out


def collect_pose_scores(pose):
    """Collect only pickle-safe primitive scores from pose caches.

    Avoid rosetta.core.pose.getPoseExtraScore() as a fallback: some PyRosetta
    builds call Rosetta's C++ assertion handler when a key is absent, which
    cannot be caught reliably by Python try/except.
    """
    record = {}

    for attr in ("scores", "cache"):
        try:
            cache = getattr(pose, attr)
            temp = {}
            flatten_mapping(cache, temp)
            for k, v in temp.items():
                if isinstance(v, (str, int, float, bool)):
                    record[str(k)] = v
                else:
                    try:
                        record[str(k)] = float(v)
                    except Exception:
                        # Skip PyRosetta std::map and other C++ wrapper objects.
                        pass
        except Exception:
            pass

    return record


def add_filter_value(record, xml_objects, pose, filter_name):
    """Compute a RosettaScripts filter value if it is not already cached."""
    if filter_name in record and record[filter_name] != "":
        return
    try:
        record[filter_name] = to_python_scalar(xml_objects.get_filter(filter_name).report_sm(pose))
    except Exception as exc:
        record[filter_name] = ""
        record[f"_{filter_name}_error"] = str(exc).splitlines()[0] if str(exc) else "failed"


def add_simple_metric_value(record, xml_objects, pose, metric_name):
    """Compute a RosettaScripts SimpleMetric value if it is not already cached."""
    if metric_name in record and record[metric_name] != "":
        return
    try:
        raw_value = xml_objects.get_simple_metric(metric_name).calculate(pose)
        if metric_name == "ec_metric":
            record[metric_name] = extract_avg_metric(raw_value)
        else:
            record[metric_name] = to_python_scalar(raw_value)
    except Exception as exc:
        record[metric_name] = ""
        record[f"_{metric_name}_error"] = str(exc).splitlines()[0] if str(exc) else "failed"


def setup_interface_foldtree_by_chains(pose, receptor_chain_ids, ligand_chain_ids):
    """Define jump 1 as receptor-chain group versus ligand-chain group.

    Rosetta filters such as Ddg(jump=1) and BuriedUnsatHbonds2(jump_number=1)
    are jump-based, not selector-based. For multichain systems, explicitly set
    the FoldTree so jump 1 corresponds to the user-specified chain groups, e.g.
    receptor A,C and ligand B -> partners string "AC_B".
    """
    receptor_chain_ids = parse_chain_ids(receptor_chain_ids, "receptor chain IDs")
    ligand_chain_ids = parse_chain_ids(ligand_chain_ids, "ligand chain IDs")
    partners = "".join(receptor_chain_ids) + "_" + "".join(ligand_chain_ids)

    try:
        from pyrosetta.rosetta.protocols.docking import setup_foldtree
        from pyrosetta.rosetta.utility import vector1_int

        movable_jumps = vector1_int()
        movable_jumps.append(1)
        setup_foldtree(pose, partners, movable_jumps)
    except Exception as exc:
        raise RuntimeError(f"failed to set Rosetta FoldTree for partners {partners!r}: {exc}")
    return partners


def calculate_rosetta_metrics(pdb_path, receptor_chain_ids, ligand_chain_ids, paths):
    receptor_chain_ids = parse_chain_ids(receptor_chain_ids, "receptor chain IDs")
    ligand_chain_ids = parse_chain_ids(ligand_chain_ids, "ligand chain IDs")
    init_pyrosetta_once(paths["pyrosetta_flags"])

    import pyrosetta
    from pyrosetta.rosetta.protocols.rosetta_scripts import XmlObjects

    with tempfile.TemporaryDirectory(prefix="rank_pyrosetta_") as tmp_dir:
        base = pdb_name(pdb_path)
        local_pdb = os.path.join(tmp_dir, f"{base}_selected.pdb")
        source_pdb = os.path.join(tmp_dir, f"{base}.pdb")
        local_xml = os.path.join(tmp_dir, "rosetta_chainids.xml")
        copy_or_unzip_pdb(pdb_path, source_pdb)

        # Keep only the user-selected receptor and ligand chains, but preserve
        # their original PDB chain IDs. The XML is patched accordingly below.
        write_ordered_chain_pdb(source_pdb, local_pdb, receptor_chain_ids, ligand_chain_ids)
        patch_rosetta_xml_chain_selectors(
            paths["rosetta_xml"], local_xml, receptor_chain_ids, ligand_chain_ids
        )

        pose = pyrosetta.pose_from_pdb(local_pdb)
        setup_interface_foldtree_by_chains(pose, receptor_chain_ids, ligand_chain_ids)

        # Parse the XML but do not run the full ParsedProtocol. We only need the
        # five reported metrics, and explicit calculation avoids unsafe access to
        # pose extra scores as well as non-pickleable PyRosetta cache objects.
        xml_objects = XmlObjects.create_from_file(local_xml, pose)

        record = {}
        for filter_name in ("ddg", "ddg_norepack", "sc_metric", "buried_Hbonds"):
            add_filter_value(record, xml_objects, pose, filter_name)
        if not paths.get("skip_ec", False):
            add_simple_metric_value(record, xml_objects, pose, "ec_metric")
        else:
            record["ec_metric"] = ""

        return make_pickle_safe({
            "rosetta_ddg": metric_value(record, ["ddg"]),
            "rosetta_ddg_norepack": metric_value(record, ["ddg_norepack"]),
            "sc": metric_value(record, ["sc_metric"]),
            "ec": extract_avg_metric(metric_value(record, ["ec_metric"])),
            "buried_Hbonds": metric_value(record, ["buried_Hbonds"]),
        })


def calculate_plip_metrics(pdb_path, receptor_chain_ids, ligand_chain_ids, paths):
    receptor_chain_ids = parse_chain_ids(receptor_chain_ids, "receptor chain IDs")
    ligand_chain_ids = parse_chain_ids(ligand_chain_ids, "ligand chain IDs")
    plip_path = paths["plip"]
    plip_timeout = paths.get("plip_timeout", None)

    # The chains used for PLIP backbone/mainchain counting do not have to be
    # identical to the whole receptor group used by Rosetta/Vina.  For example,
    # receptor_chain_ids may be A,C, but only C may be the peptide chain whose
    # backbone H-bonds should be counted.
    plip_count_chain_ids = paths.get("plip_count_chain_ids") or receptor_chain_ids
    plip_count_chain_ids = parse_chain_ids(plip_count_chain_ids, "PLIP count peptide chain IDs")

    # Keep count mode and hotspot mode separate.  Some PLIP builds silently
    # return an empty XML when --peptides receives comma-separated chains such
    # as A,C.  per_chain is slower but reproduces the original backbone-count
    # script more faithfully.  Hotspot mode can stay combined for speed when
    # the ligand/design chain is single-chain.
    plip_count_mode = paths.get("plip_count_mode", "per_chain")
    plip_hotspot_mode = paths.get("plip_hotspot_mode", "combined")

    with tempfile.TemporaryDirectory(prefix="rank_plip_") as tmp_dir:
        base = pdb_name(pdb_path)
        source_pdb = os.path.join(tmp_dir, f"{base}.pdb")
        selected_pdb = os.path.join(tmp_dir, f"{base}_selected.pdb")
        copy_or_unzip_pdb(pdb_path, source_pdb)
        write_ordered_chain_pdb(source_pdb, selected_pdb, receptor_chain_ids, ligand_chain_ids)

        plip_trim_cutoff = float(paths.get("plip_trim_cutoff", 20.0) or 0.0)
        count_pdb = selected_pdb
        hotspot_pdb = selected_pdb
        if plip_trim_cutoff > 0:
            # Only trim the PLIP count orientation.  Keep the ligand/design
            # chain(s) complete, and retain only the receptor-peptide residues
            # close to them.  Hotspot orientation deliberately uses the full
            # selected receptor-ligand structure to preserve the original
            # hotspot definition and avoid chain-fragment artifacts.
            count_pdb = os.path.join(tmp_dir, f"{base}_plip_count_interface.pdb")
            write_plip_interface_pdb(
                selected_pdb, count_pdb,
                full_chain_ids=ligand_chain_ids,
                trim_chain_ids=plip_count_chain_ids,
                cutoff=plip_trim_cutoff,
            )

        # 1) Count orientation: selected receptor-peptide chain(s) as PLIP
        #    --peptides; used for total interaction and mainchain-Hbond counts.
        #    Filter PLIP XML by partner chain = ligand_chain_ids, otherwise the
        #    local PDB may also count receptor--receptor contacts among trimmed
        #    nearby chains.
        counts = count_plip_interactions_for_chains(
            plip_path, count_pdb, plip_count_chain_ids, tmp_dir,
            mode=plip_count_mode, timeout=plip_timeout,
            allowed_partner_chain_ids=ligand_chain_ids,
        )

        # 2) Hotspot orientation: ligand/design chain(s) as PLIP --peptides;
        #    used for receptor-hotspot weighted coverage.  Use the full selected
        #    structure and filter reported receptor residues to receptor_chain_ids.
        hotspot_map = extract_hotspot_interactions_for_chains(
            plip_path, hotspot_pdb, ligand_chain_ids, tmp_dir,
            mode=plip_hotspot_mode, timeout=plip_timeout,
            allowed_receptor_chain_ids=receptor_chain_ids,
        )

    num_hbonds = counts["hb_mainchain"] + counts["hb_sidechain"]
    return {
        "num(interaction)": sum_counts(counts),
        "num(H_bonds)": num_hbonds,
        "num(mainchain_Hbonds)": counts["hb_mainchain"],
        "_hotspot_residue_interactions": hotspot_map,
    }

def empty_result(path):
    row = {column: "" for column in OUTPUT_COLUMNS}
    row["pdb_name"] = pdb_name(path)
    row["_input_path"] = path
    row["_hotspot_residue_interactions"] = {}
    row["_errors"] = []
    return row


def process_one_pdb(task):
    pdb_path, receptor_chain_ids, ligand_chain_ids, paths = task
    row = empty_result(pdb_path)

    try:
        abs_bsa, rel_bsa = calculate_bsa(pdb_path, receptor_chain_ids, ligand_chain_ids)
        row["absBSA"] = abs_bsa
        row["relBSA"] = rel_bsa
    except Exception as exc:
        row["_errors"].append(f"BSA: {exc}")

    try:
        row.update(calculate_plip_metrics(pdb_path, receptor_chain_ids, ligand_chain_ids, paths))
    except Exception as exc:
        row["_errors"].append(f"PLIP: {exc}")

    try:
        row["vina score"] = calculate_vina_score(pdb_path, receptor_chain_ids, ligand_chain_ids, paths)
    except Exception as exc:
        row["_errors"].append(f"Vina: {exc}")

    try:
        row.update(calculate_rosetta_metrics(pdb_path, receptor_chain_ids, ligand_chain_ids, paths))
    except Exception as exc:
        row["_errors"].append(f"Rosetta: {exc}")

    return make_pickle_safe(row)


def run_tasks(tasks, num_processors):
    if num_processors <= 1:
        return [process_one_pdb(task) for task in progress_iter(tasks, desc="rank")]

    results = []
    with ProcessPoolExecutor(max_workers=num_processors) as executor:
        futures = [executor.submit(process_one_pdb, task) for task in tasks]
        for future in progress_iter(as_completed(futures), total=len(futures), desc="rank"):
            results.append(future.result())
    order = {task[0]: i for i, task in enumerate(tasks)}
    results.sort(key=lambda row: order.get(row.get("_input_path"), 10**12))
    return results


def resolve_rosetta_xml_path(xml_path):
    """Resolve the RosettaScripts XML path with convenient local fallbacks."""
    if xml_path and os.path.exists(xml_path):
        return os.path.abspath(xml_path)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "RosettaRanking0109_order.xml"),
        os.path.join(script_dir, "RosettaRanking0109_order(1).xml"),
        os.path.join(script_dir, "ref", "Rank", "RosettaRanking0109_order.xml"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)

    return os.path.abspath(xml_path)


def main():
    parser = argparse.ArgumentParser(description="Calculate ranking metrics for relaxed PDB files.")
    parser.add_argument("-i", "--input", required=True, help="input relaxed PDB directory")
    parser.add_argument("-o", "--output", required=True, help="output CSV path")
    parser.add_argument(
        "--ligand_chain_ids", "--ligand_chains", "--ligand_chain",
        dest="ligand_chain_ids", required=True,
        help="ligand chain ID(s), comma- or space-separated, e.g. L or B,C",
    )
    parser.add_argument(
        "--receptor_chain_ids", "--receptor_chains", "--receptor_chain",
        dest="receptor_chain_ids", required=True,
        help="receptor chain ID(s), comma- or space-separated, e.g. A or A,B",
    )
    parser.add_argument("-p", "--num_processors", type=int, default=1)
    parser.add_argument("--topk", type=int, default=10, help="top-K hotspot residues")
    parser.add_argument("--plip_mode", choices=["combined", "per_chain"], default=None,
                        help="legacy shortcut: set both --plip_count_mode and --plip_hotspot_mode")
    parser.add_argument("--plip_count_mode", choices=["combined", "per_chain"], default=None,
                        help="PLIP mode for num(interaction)/mainchain-Hbond counts; default per_chain for correctness")
    parser.add_argument("--plip_hotspot_mode", choices=["combined", "per_chain"], default=None,
                        help="PLIP mode for hotspot coverage; default combined for speed")
    parser.add_argument("--plip_count_chain_ids", "--plip_count_chains", "--plip_backbone_chain_ids",
                        dest="plip_count_chain_ids", default=None,
                        help="chain ID(s) used as PLIP --peptides for num(interaction)/mainchain-Hbond counts; default = receptor_chain_ids")
    parser.add_argument("--plip_timeout", type=float, default=300.0,
                        help="timeout in seconds for each PLIP call; set <=0 to disable timeout")
    parser.add_argument("--plip_trim_cutoff", type=float, default=20.0,
                        help="trim only the PLIP count input to receptor-peptide residues within this distance (Angstrom) of ligand/design chain(s); hotspot PLIP uses the full selected structure. Set <=0 to disable count trimming")
    parser.add_argument("--vina_path", default=DEFAULT_VINA, help="vina executable name/path; default uses active environment PATH")
    parser.add_argument("--mgl_python", default=DEFAULT_MGL_PYTHON,
                        help="MGLTools Python runner. Default 'auto' uses $MGLTOOLS_PYTHON, then $CONDA_PREFIX/bin/python2.7, then python2.7/pythonsh from PATH. Use direct/none to call prepare scripts directly")
    parser.add_argument("--prepare_ligand", default=DEFAULT_PREP_LIGAND, help="prepare_ligand4.py name/path; default uses active environment PATH")
    parser.add_argument("--prepare_receptor", default=DEFAULT_PREP_RECEPTOR, help="prepare_receptor4.py name/path; default uses active environment PATH")
    parser.add_argument("--pyrosetta_flags", default=DEFAULT_PYROSETTA_FLAGS,
                        help="flags passed to pyrosetta.init()")
    parser.add_argument("--skip_ec", action="store_true",
                        help="skip Rosetta ElectrostaticComplementarityMetric/APBS and leave ec blank")
    parser.add_argument("--rosetta_xml", default=DEFAULT_ROSETTA_XML)
    parser.add_argument("--plip_path", default=DEFAULT_PLIP, help="plip executable name/path; default uses active environment PATH")
    parser.add_argument("--error_output", default=None,
                        help="optional TSV file for per-structure metric errors; default is <output>.errors.tsv")
    args = parser.parse_args()

    paths = {
        "vina": args.vina_path,
        "mgl_python": args.mgl_python,
        "prep_ligand": args.prepare_ligand,
        "prep_receptor": args.prepare_receptor,
        "pyrosetta_flags": args.pyrosetta_flags,
        "skip_ec": args.skip_ec,
        "rosetta_xml": resolve_rosetta_xml_path(args.rosetta_xml),
        "plip": args.plip_path,
        "plip_count_mode": args.plip_count_mode or args.plip_mode or "per_chain",
        "plip_hotspot_mode": args.plip_hotspot_mode or args.plip_mode or "combined",
        "plip_count_chain_ids": args.plip_count_chain_ids,
        "plip_timeout": None if args.plip_timeout is not None and args.plip_timeout <= 0 else args.plip_timeout,
        "plip_trim_cutoff": args.plip_trim_cutoff,
    }

    warn_missing_runtime_tools(paths)

    receptor_chain_ids = parse_chain_ids(args.receptor_chain_ids, "--receptor_chain_ids")
    ligand_chain_ids = parse_chain_ids(args.ligand_chain_ids, "--ligand_chain_ids")

    files = pdb_files(args.input)
    tasks = [(path, receptor_chain_ids, ligand_chain_ids, paths) for path in files]
    results = run_tasks(tasks, max(1, args.num_processors))
    hotspot_scores = compute_hotspot_weighted_scores(results, args.topk)
    for row in results:
        row["hotspot_occupoed weighted"] = hotspot_scores.get(row["_input_path"], 0.0)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in results:
            writer.writerow({column: row.get(column, "") for column in OUTPUT_COLUMNS})

    failed = [row for row in results if row.get("_errors")]
    if failed:
        print(f"completed with metric errors for {len(failed)}/{len(results)} files")
        for row in failed[:20]:
            print(f"{row['pdb_name']}: {'; '.join(row['_errors'])}")

        error_output = args.error_output or (args.output + ".errors.tsv")
        with open(error_output, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=ERROR_COLUMNS, delimiter="	")
            writer.writeheader()
            for row in failed:
                writer.writerow({
                    "pdb_name": row.get("pdb_name", ""),
                    "input_path": row.get("_input_path", ""),
                    "errors": "; ".join(row.get("_errors", [])),
                })
        print(f"wrote metric error report {error_output}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
