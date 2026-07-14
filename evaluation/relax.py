#!/usr/bin/env python3
import argparse
import io
import multiprocessing as mp
import os
import re
from functools import lru_cache
import xml.etree.ElementTree as ET

openmm = None
openmm_app = None
unit = None
ENERGY = None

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


def load_openmm():
    global openmm, openmm_app, unit, ENERGY
    if openmm is not None:
        return
    import openmm as _openmm
    from openmm import app as _openmm_app
    from openmm import unit as _unit

    openmm = _openmm
    openmm_app = _openmm_app
    unit = _unit
    ENERGY = unit.kilocalories_per_mole


def load_pdbfixer():
    import pdbfixer
    return pdbfixer


def progress(iterable, **kwargs):
    try:
        from tqdm import tqdm
        return tqdm(iterable, **kwargs)
    except ImportError:
        return iterable


def get_tqdm():
    try:
        from tqdm import tqdm
        return tqdm
    except ImportError:
        return None


def residue_xml(cyclic_type):
    filename = "residue_thioether.xml" if cyclic_type == "thioether" else "residue.xml"
    base_dir = os.path.dirname(__file__)
    for path in (
        os.path.join(base_dir, filename),
        os.path.join(base_dir, "ref", filename),
    ):
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"cannot find {filename}")


@lru_cache(maxsize=None)
def custom_residue_bonds(cyclic_type):
    bonds = {}
    tree = ET.parse(residue_xml(cyclic_type))
    for residue in tree.findall(".//Residue"):
        res_name = residue.attrib["name"]
        bonds[res_name] = [
            (bond.attrib["atomName1"], bond.attrib["atomName2"])
            for bond in residue.findall("Bond")
        ]
    return bonds


@lru_cache(maxsize=None)
def custom_residue_atoms(cyclic_type):
    """Return atom names defined in residue.xml/residue_thioether.xml."""
    atoms = {}
    tree = ET.parse(residue_xml(cyclic_type))
    for residue in tree.findall(".//Residue"):
        res_name = residue.attrib["name"]
        atoms[res_name] = {
            atom.attrib["name"]
            for atom in residue.findall("Atom")
        }
    return atoms


@lru_cache(maxsize=None)
def custom_residue_hydrogen_bonds(cyclic_type):
    """
    Return hydrogen-to-heavy-atom bond map from the custom residue XML.

    The input PDB hydrogens are stripped before relaxation.  OpenMM's
    Modeller.addHydrogens() does not reliably add hydrogens for custom
    residues defined only by a ForceField XML, so these H atoms must be
    created before createSystem().
    """
    h_bonds = {}
    tree = ET.parse(residue_xml(cyclic_type))

    for residue in tree.findall(".//Residue"):
        res_name = residue.attrib["name"]
        atom_names = {atom.attrib["name"] for atom in residue.findall("Atom")}
        h_names = {name for name in atom_names if name.upper().startswith("H")}
        h_bonds[res_name] = {}

        for bond in residue.findall("Bond"):
            a1 = bond.attrib["atomName1"]
            a2 = bond.attrib["atomName2"]

            if a1 in h_names and a2 not in h_names:
                h_bonds[res_name].setdefault(a1, []).append(a2)
            elif a2 in h_names and a1 not in h_names:
                h_bonds[res_name].setdefault(a2, []).append(a1)

    return h_bonds


def norm_res(name):
    return ALIASES.get(str(name).strip(), str(name).strip())


def atom_name_for_template(res_name, atom_name):
    atom_name = atom_name.strip()
    if res_name == "ASPA" and atom_name == "OD":
        return "OD1"
    if res_name in {"ACE", "NME"}:
        return {
            "CH3": "CA",
            "H1": "HB1",
            "H2": "HB2",
            "H3": "HB3",
        }.get(atom_name, atom_name)
    return atom_name


def chain_residues(topology):
    return {chain.id: list(chain.residues()) for chain in topology.chains()}


def parse_chain_ids(chain_ids):
    if chain_ids is None:
        return set()
    return {chain_id.strip() for chain_id in str(chain_ids).split(",") if chain_id.strip()}


def select_chains(topology, positions, chain_ids, keep=True):
    modeller = openmm_app.Modeller(topology, positions)
    chain_ids = set(chain_ids)
    residues_to_delete = [
        residue
        for chain in modeller.topology.chains()
        for residue in chain.residues()
        if (chain.id in chain_ids) != keep
    ]
    modeller.delete(residues_to_delete)
    return modeller


def topology_to_pdb_string(topology, positions):
    handle = io.StringIO()
    openmm_app.PDBFile.writeFile(topology, positions, handle, keepIds=True)
    return handle.getvalue()


def positions_value_in_unit(positions, target_unit):
    if hasattr(positions, "value_in_unit"):
        return positions.value_in_unit(target_unit)
    return [
        pos.value_in_unit(target_unit) if hasattr(pos, "value_in_unit") else pos
        for pos in positions
    ]


def copy_heavy_atoms_from_chain(new_topology, new_positions, source_chain, source_positions, atom_map):
    new_chain = new_topology.addChain(source_chain.id)
    for source_residue in source_chain.residues():
        new_residue = new_topology.addResidue(
            source_residue.name,
            new_chain,
            source_residue.id,
            getattr(source_residue, "insertionCode", ""),
        )
        for source_atom in source_residue.atoms():
            if is_hydrogen(source_atom):
                continue
            new_atom = new_topology.addAtom(source_atom.name, source_atom.element, new_residue, source_atom.id)
            atom_map[source_atom] = new_atom
            new_positions.append(source_positions[source_atom.index])


def add_preserved_bonds(new_topology, source_topology, atom_map):
    for atom1, atom2 in source_topology.bonds():
        if atom1 in atom_map and atom2 in atom_map:
            new_topology.addBond(atom_map[atom1], atom_map[atom2])


def full_length_heavy_atom_output(source_topology, source_positions, minimized_topology, minimized_positions, ligand_chains):
    ligand_chains = set(ligand_chains)
    minimized_ligand_chains = {chain.id: chain for chain in minimized_topology.chains() if chain.id in ligand_chains}
    new_topology = openmm_app.Topology()
    new_positions = []
    source_atom_map = {}
    minimized_atom_map = {}
    output_unit = getattr(source_positions, "unit", unit.nanometer)
    source_position_values = positions_value_in_unit(source_positions, output_unit)
    minimized_position_values = positions_value_in_unit(minimized_positions, output_unit)

    for source_chain in source_topology.chains():
        if source_chain.id in ligand_chains:
            minimized_chain = minimized_ligand_chains.get(source_chain.id)
            if minimized_chain is None:
                raise ValueError(f"minimized ligand chain {source_chain.id} not found")
            copy_heavy_atoms_from_chain(
                new_topology,
                new_positions,
                minimized_chain,
                minimized_position_values,
                minimized_atom_map,
            )
        else:
            copy_heavy_atoms_from_chain(
                new_topology,
                new_positions,
                source_chain,
                source_position_values,
                source_atom_map,
            )

    add_preserved_bonds(new_topology, source_topology, source_atom_map)
    add_preserved_bonds(new_topology, minimized_topology, minimized_atom_map)
    return new_topology, unit.Quantity(new_positions, output_unit)


def positions_in_angstrom(positions):
    if hasattr(positions, "value_in_unit"):
        return positions.value_in_unit(unit.angstrom)
    return [pos.value_in_unit(unit.angstrom) for pos in positions]


def is_hydrogen(atom):
    return atom.element is not None and atom.element.name == "hydrogen"


def residue_atom_positions(residue, positions_angstrom, atom_name=None, heavy_only=True):
    coords = []
    for atom in residue.atoms():
        if atom_name is not None and atom.name != atom_name:
            continue
        if heavy_only and is_hydrogen(atom):
            continue
        coords.append(positions_angstrom[atom.index])
    return coords


def crop_receptor_by_ligand_ca(topology, positions, ligand_chains, distance_angstrom=20.0):
    import numpy as np

    ligand_chains = set(ligand_chains)
    positions_angstrom = positions_in_angstrom(positions)
    ligand_positions = []
    receptor_residues = []
    receptor_total = 0

    for chain in topology.chains():
        for residue in chain.residues():
            if chain.id in ligand_chains:
                ligand_positions.extend(residue_atom_positions(residue, positions_angstrom, atom_name="CA"))
            else:
                receptor_total += 1
                receptor_residues.append(residue)

    if not ligand_positions:
        for chain in topology.chains():
            if chain.id not in ligand_chains:
                continue
            for residue in chain.residues():
                ligand_positions.extend(residue_atom_positions(residue, positions_angstrom, heavy_only=True))
    if not ligand_positions:
        raise ValueError(f"cannot crop receptor: no ligand CA or heavy atoms found for chain(s) {','.join(sorted(ligand_chains))}")

    ligand_array = np.asarray(ligand_positions, dtype=float)
    residues_to_delete = []
    receptor_kept = 0
    cutoff_sq = float(distance_angstrom) ** 2

    for residue in receptor_residues:
        ca_positions = residue_atom_positions(residue, positions_angstrom, atom_name="CA")
        keep = False
        for ca_position in ca_positions:
            delta = ligand_array - np.asarray(ca_position, dtype=float)
            if float(np.min(np.sum(delta * delta, axis=1))) <= cutoff_sq:
                keep = True
                break
        if keep:
            receptor_kept += 1
        else:
            residues_to_delete.append(residue)

    modeller = openmm_app.Modeller(topology, positions)
    modeller.delete(residues_to_delete)
    return modeller.topology, modeller.positions, receptor_total, receptor_kept


def fix_receptor_chains(topology, positions, ligand_chains, add_missing_residues=True):
    receptor = select_chains(topology, positions, ligand_chains, keep=False)
    if not any(True for _ in receptor.topology.atoms()):
        return receptor

    pdbfixer = load_pdbfixer()
    pdb_text = topology_to_pdb_string(receptor.topology, receptor.positions)
    fixer = pdbfixer.PDBFixer(pdbfile=io.StringIO(pdb_text))
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingResidues()
    if not add_missing_residues:
        fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    return openmm_app.Modeller(fixer.topology, fixer.positions)


def fix_receptor_only(pdb, ligand_chains, crop_receptor=False, crop_distance=20.0):
    ligand_chains = set(ligand_chains)
    topology, positions = pdb.topology, pdb.positions
    if crop_receptor:
        topology, positions, _, _ = crop_receptor_by_ligand_ca(
            topology,
            positions,
            ligand_chains,
            distance_angstrom=crop_distance,
        )
    receptor = fix_receptor_chains(topology, positions, ligand_chains, add_missing_residues=(not crop_receptor))
    ligand = select_chains(topology, positions, ligand_chains, keep=True)
    if not any(True for _ in ligand.topology.atoms()):
        raise ValueError(f"no atoms found for ligand chain(s): {','.join(sorted(ligand_chains))}")
    receptor.add(ligand.topology, ligand.positions)
    return receptor.topology, receptor.positions


def describe_residue(residue):
    chain_id = residue.chain.id if residue.chain is not None else "?"
    insertion = str(getattr(residue, "insertionCode", "") or "").strip()
    insertion = insertion if insertion else ""
    return (
        f"chain={chain_id}, residue_id={residue.id}{insertion}, "
        f"name={residue.name}, openmm_index={residue.index}"
    )


def locate_openmm_residue(topology, residue_number, residue_name=None):
    residues = list(topology.residues())
    candidates = []
    for residue in residues:
        if residue.index == residue_number:
            candidates.append(("OpenMM residue.index", residue))
        if residue.index + 1 == residue_number:
            candidates.append(("OpenMM residue.index + 1", residue))
        if str(residue.id).strip() == str(residue_number):
            candidates.append(("PDB residue id", residue))

    seen = set()
    matched_name_lines = []
    other_lines = []
    for source, residue in candidates:
        key = (source, residue.index, residue.chain.id, residue.id)
        if key in seen:
            continue
        seen.add(key)
        if residue_name is not None and residue.name != residue_name:
            note = f" ({source}; name differs from reported {residue_name})"
            other_lines.append(f"{describe_residue(residue)}{note}")
        else:
            note = f" ({source})"
            matched_name_lines.append(f"{describe_residue(residue)}{note}")
    return matched_name_lines + other_lines


def annotate_openmm_error(exc, topology, input_path):
    message = str(exc)
    match = re.search(r"No template found for residue\s+(\d+)\s+\(([^)]+)\)", message)
    if not match:
        return message

    residue_number = int(match.group(1))
    residue_name = match.group(2)
    locations = locate_openmm_residue(topology, residue_number, residue_name=residue_name)
    if not locations:
        return (
            f"{message}\n"
            f"Could not map OpenMM residue {residue_number} ({residue_name}) in {input_path}."
        )
    return (
        f"{message}\n"
        f"OpenMM residue {residue_number} ({residue_name}) in {input_path} may correspond to:\n"
        + "\n".join(f"  - {line}" for line in locations)
    )


def residue_names(residues):
    return [norm_res(res.name) for res in residues]


def keep_residue_for_relax(residue, include_het=False):
    """
    Decide whether an input residue should be copied into the OpenMM relaxation topology.

    By default, non-standard HETATM residues such as NAG, waters, ions, and
    crystallographic additives are removed before relaxation.  ACE and NME are
    kept because they are peptide caps used by the generated ligand.
    """
    if include_het:
        return True

    name = norm_res(residue.name)
    return name in AA20 or name in {"ACE", "NME"}


def filtered_chain_residues(topology, include_het=False):
    return {
        chain.id: [res for res in chain.residues() if keep_residue_for_relax(res, include_het=include_het)]
        for chain in topology.chains()
    }


def infer_cyclic_chain(topology, cyclic_type, include_het=False):
    candidates = []
    for chain_id, residues in filtered_chain_residues(topology, include_het=include_het).items():
        names = residue_names(residues)
        if len(names) < 2:
            continue

        if cyclic_type == "headtail":
            if all(name in AA20 for name in names):
                candidates.append((chain_id, residues))
        elif cyclic_type == "disulf":
            if (
                len(names) >= 4
                and names[0] == "ACE"
                and names[1] == "CYS"
                and names[-2] == "CYS"
                and names[-1] == "NME"
            ):
                candidates.append((chain_id, residues))
        elif cyclic_type == "thioether":
            if len(names) >= 3 and names[0] == "ACE" and names[-2] == "CYS" and names[-1] == "NME":
                candidates.append((chain_id, residues))
        elif cyclic_type == "isopep":
            if len(names) >= 4 and names[0] == "ACE" and names[-1] == "NME":
                pair = (names[1], names[-2])
                if pair in {("LYS", "ASP"), ("ASP", "LYS")}:
                    candidates.append((chain_id, residues))

    if not candidates:
        raise ValueError(f"cannot infer cyclic chain for type={cyclic_type}")
    return candidates[-1]


def get_ligand_cyclic_chain(topology, ligand_chains, cyclic_type, include_het=False):
    ligand_chains = set(ligand_chains)
    filtered = filtered_chain_residues(topology, include_het=include_het)
    candidates = [
        (chain_id, residues)
        for chain_id, residues in filtered.items()
        if chain_id in ligand_chains and len(residues) > 0
    ]
    if len(candidates) != 1:
        found = ", ".join(chain_id for chain_id, _ in candidates) or "none"
        raise ValueError(
            f"expected exactly one ligand chain for cyclic ligand, got {found}; "
            f"ligand_chain={','.join(sorted(ligand_chains))}, type={cyclic_type}"
        )
    return candidates[0]


def cyclic_sites(residues, cyclic_type):
    if cyclic_type == "headtail":
        return [residues[0], residues[-1]]
    if cyclic_type == "disulf":
        return [residues[1], residues[-2]]
    if cyclic_type == "thioether":
        return [residues[0], residues[-2]]
    if cyclic_type == "isopep":
        return [residues[1], residues[-2]]
    raise ValueError(f"unknown type: {cyclic_type}")


def template_res_name(old_res, special_residues, cyclic_type):
    name = norm_res(old_res.name)
    if old_res not in special_residues:
        return name
    if cyclic_type in {"disulf", "thioether"} and name == "CYS":
        return "CYSC"
    if cyclic_type == "isopep":
        if name == "LYS":
            return "LYSA"
        if name == "ASP":
            return "ASPA"
    return name


def find_atom(residue, atom_name):
    for atom in residue.atoms():
        if atom.name == atom_name:
            return atom
    return None


def atom_element(atom):
    return None if atom.element is None else atom.element.symbol


def cap_atom_name_for_template(residue, atom, bond_neighbors):
    res_name = norm_res(residue.name)
    element = atom_element(atom)
    if res_name == "ACE":
        if element == "O":
            return "O"
        if element == "C":
            for neighbor in bond_neighbors.get(atom, []):
                if atom_element(neighbor) == "O" or (neighbor.residue != residue and neighbor.name == "N"):
                    return "C"
            return "CH3"
    if res_name == "NME":
        if element == "N":
            return "N"
        if element == "C":
            return "CH3"
    return atom.name



def cap_atom_name_by_geometry(residue, atom, old_positions, fallback_name):
    """
    Robustly assign ACE/NME heavy-atom names even when the input PDB has no
    reliable CONECT records or has duplicate names such as two ACE atoms both
    named C.  The names are then passed through atom_name_for_template(), so
    CH3 becomes CA for the custom ACE/NME templates used by this script.
    """
    name = norm_res(residue.name)
    element = atom_element(atom)

    if name == "ACE":
        if element == "O":
            return "O"
        if element == "C":
            carbons = [a for a in residue.atoms() if atom_element(a) == "C"]
            oxygens = [a for a in residue.atoms() if atom_element(a) == "O"]
            if len(carbons) >= 2 and len(oxygens) >= 1:
                import numpy as np
                o_positions = [np.asarray(old_positions[o.index], dtype=float) for o in oxygens]

                def min_o_dist(c_atom):
                    c_pos = np.asarray(old_positions[c_atom.index], dtype=float)
                    return min(float(np.linalg.norm(c_pos - o_pos)) for o_pos in o_positions)

                carbonyl_c = min(carbons, key=min_o_dist)
                return "C" if atom == carbonyl_c else "CH3"
            return fallback_name

    if name == "NME":
        if element == "N":
            return "N"
        if element == "C":
            return "CH3"

    return fallback_name


def peptide_link_candidate(res1, res2):
    name1, name2 = norm_res(res1.name), norm_res(res2.name)
    left_ok = name1 in AA20 or name1 == "ACE"
    right_ok = name2 in AA20 or name2 == "NME"
    return left_ok and right_ok


def _safe_int_resid(residue):
    try:
        return int(str(residue.id).strip())
    except Exception:
        return None


def _icode_rank(insertion_code):
    """Rank insertion codes so '' is immediately before 'A'."""
    code = str(insertion_code or "").strip()
    if code == "":
        return ord("A") - 1
    return ord(code[0])


def is_consecutive_peptide_residue(res1, res2):
    """
    Return True only when res1 and res2 should be connected by a normal peptide bond.

    The old script connected residues simply because they were adjacent in the PDB
    file. That is unsafe for receptor fragments with missing loops or for residues
    followed by HETATM groups such as NAG.
    """
    if not peptide_link_candidate(res1, res2):
        return False

    name1, name2 = norm_res(res1.name), norm_res(res2.name)

    # ACE -> AA and AA -> NME are local terminal caps. Their residue numbering is
    # often artificial, so allow the peptide link if they are adjacent in the file.
    if name1 == "ACE" or name2 == "NME":
        return True

    id1 = _safe_int_resid(res1)
    id2 = _safe_int_resid(res2)
    if id1 is None or id2 is None:
        return False

    if id2 - id1 == 1:
        return True

    # Handle rare insertion-code-only progression, e.g. 100A -> 100B.
    if id2 == id1 and _icode_rank(res2.insertionCode) - _icode_rank(res1.insertionCode) == 1:
        return True

    return False


def should_add_oxt(old_res, next_old_res, cyclic_old_residues, add_oxt_to_cyclic_chain=False):
    """
    Decide whether old_res should be treated as a C-terminal standard amino acid.

    OXT is added when a standard amino acid is the last residue of a protein
    fragment, or when the next residue is not a consecutive peptide residue.
    The cyclic ligand is excluded by default, because its terminal chemistry is
    handled separately by explicit cyclic bonds or ACE/NME caps.
    """
    name = norm_res(old_res.name)

    if name not in AA20:
        return False

    if (not add_oxt_to_cyclic_chain) and old_res in cyclic_old_residues:
        return False

    if find_atom(old_res, "OXT") is not None:
        return False

    if next_old_res is None:
        return True

    next_name = norm_res(next_old_res.name)

    # AA -> NME is already capped; do not create a free C terminus.
    if next_name == "NME":
        return False

    # AA -> HETATM/non-protein residue, e.g. NAG: treat AA as C-terminal.
    if next_name not in AA20:
        return True

    # AA -> AA but residue numbers/insertion codes indicate a chain break.
    if not is_consecutive_peptide_residue(old_res, next_old_res):
        return True

    return False


def should_start_new_chain(prev_old_res, old_res):
    """
    Decide whether old_res should start a new OpenMM Chain object.

    This is essential for internal protein fragments.  If a receptor chain has
    a missing loop, the first residue after the gap must be the first residue of
    a new Topology chain so that OpenMM can apply an N-terminal template and
    add the correct N-terminal hydrogens.  Merely omitting the C-N peptide bond
    is not enough, because OpenMM terminal patches are chain-boundary aware.
    """
    if prev_old_res is None:
        return True

    # Keep normal peptide/cap fragments in the same chain.  This includes
    # ACE -> AA, AA -> AA with consecutive residue ids, and AA -> NME.
    if is_consecutive_peptide_residue(prev_old_res, old_res):
        return False

    # Anything else is a topology fragment boundary: AA -> HETATM, HETATM -> AA,
    # AA -> AA across a numbering gap, ligand/glycan/ion blocks, etc.
    return True


def included_residue_entries(old_residues, include_het=False):
    """Return (original_index, residue) entries that will be copied."""
    return [
        (idx, res)
        for idx, res in enumerate(old_residues)
        if keep_residue_for_relax(res, include_het=include_het)
    ]


def adjacent_in_original_residue_list(entry1, entry2):
    """Whether two included residues were directly adjacent before HET filtering."""
    return entry2[0] - entry1[0] == 1


def infer_oxt_position(c_pos, o_pos, ca_pos):
    """
    Infer an approximate OXT coordinate in nanometers.

    OpenMM PDBFile positions after value_in_unit(unit.nanometer) are unitless
    Vec3 objects in nm. C-O bond length is roughly 1.23 Å = 0.123 nm. This is
    only an initial coordinate; the subsequent minimization will relax it.
    """
    import numpy as np

    c = np.asarray(c_pos, dtype=float)
    o = np.asarray(o_pos, dtype=float)
    ca = np.asarray(ca_pos, dtype=float)

    v_o = o - c
    v_ca = ca - c
    norm_o = np.linalg.norm(v_o)
    norm_ca = np.linalg.norm(v_ca)

    if norm_o < 1e-8 or norm_ca < 1e-8:
        oxt = c + np.array([-0.123, 0.0, 0.0])
    else:
        v_o = v_o / norm_o
        v_ca = v_ca / norm_ca
        v_oxt = -(v_o + v_ca)
        norm_oxt = np.linalg.norm(v_oxt)
        if norm_oxt < 1e-8:
            v_oxt = -v_ca
        else:
            v_oxt = v_oxt / norm_oxt
        oxt = c + 0.123 * v_oxt

    return openmm.Vec3(float(oxt[0]), float(oxt[1]), float(oxt[2]))


def _to_np3(pos):
    import numpy as np
    return np.asarray(pos, dtype=float)


def _vec3_from_np(arr):
    return openmm.Vec3(float(arr[0]), float(arr[1]), float(arr[2]))


def _unit_vector(vec, fallback=None):
    import numpy as np
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        if fallback is None:
            fallback = np.array([1.0, 0.0, 0.0], dtype=float)
        fallback = np.asarray(fallback, dtype=float)
        fallback_norm = np.linalg.norm(fallback)
        if fallback_norm < 1e-8:
            return np.array([1.0, 0.0, 0.0], dtype=float)
        return fallback / fallback_norm
    return vec / norm


def _orthonormal_basis(axis):
    import numpy as np
    axis = _unit_vector(axis)
    trial = np.array([1.0, 0.0, 0.0], dtype=float)
    if abs(float(np.dot(axis, trial))) > 0.8:
        trial = np.array([0.0, 1.0, 0.0], dtype=float)
    u = trial - float(np.dot(trial, axis)) * axis
    u = _unit_vector(u, fallback=np.array([0.0, 0.0, 1.0], dtype=float))
    v = np.cross(axis, u)
    v = _unit_vector(v, fallback=np.array([0.0, 0.0, 1.0], dtype=float))
    return u, v


def methyl_h_positions(methyl_pos, anchor_pos, bond_length_nm=0.109):
    """
    Generate three approximate tetrahedral methyl C-H positions.

    methyl_pos and anchor_pos are unitless nm coordinates.  The methyl carbon is
    assumed to be bonded to anchor_pos.  The generated coordinates are only
    starting positions; OpenMM minimization will relax them.
    """
    import math
    import numpy as np

    methyl = _to_np3(methyl_pos)
    anchor = _to_np3(anchor_pos)
    axis = _unit_vector(methyl - anchor)  # away from the heavy-atom anchor
    u, v = _orthonormal_basis(axis)

    # In a tetrahedron, the angle between the C-anchor vector and each C-H
    # vector is ~109.47°.  Relative to the opposite axis, cos(theta)=1/3.
    cos_theta = 1.0 / 3.0
    sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)
    positions = []
    for phi in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0):
        direction = cos_theta * axis + sin_theta * (math.cos(phi) * u + math.sin(phi) * v)
        positions.append(_vec3_from_np(methyl + bond_length_nm * direction))
    return positions


def amide_h_position(n_pos, anchor1_pos, anchor2_pos, bond_length_nm=0.101):
    """Generate an approximate amide N-H position for NME."""
    import numpy as np

    n = _to_np3(n_pos)
    a1 = _to_np3(anchor1_pos)
    a2 = _to_np3(anchor2_pos)
    v1 = _unit_vector(a1 - n)
    v2 = _unit_vector(a2 - n)
    direction = _unit_vector(-(v1 + v2), fallback=np.array([0.0, 0.0, 1.0], dtype=float))
    return _vec3_from_np(n + bond_length_nm * direction)


def add_atom_if_missing(new_topology, residue, atoms, atom_name, element_symbol, position, new_positions):
    """Add an atom only if the residue does not already contain atom_name."""
    if atom_name in atoms:
        return atoms[atom_name]
    atom = new_topology.addAtom(
        atom_name,
        openmm_app.Element.getBySymbol(element_symbol),
        residue,
        atom_name,
    )
    atoms[atom_name] = atom
    new_positions.append(position)
    return atom


def _heavy_atom_neighbor_positions(residue_name, heavy_name, atoms, new_positions, cyclic_type):
    """Return positions of heavy atoms bonded to heavy_name in the custom XML."""
    h_template = custom_residue_atoms(cyclic_type).get(residue_name, set())
    neighbors = []
    for a1, a2 in custom_residue_bonds(cyclic_type).get(residue_name, []):
        if a1 == heavy_name and a2 in atoms and not a2.upper().startswith("H"):
            neighbors.append(new_positions[atoms[a2].index])
        elif a2 == heavy_name and a1 in atoms and not a1.upper().startswith("H"):
            neighbors.append(new_positions[atoms[a1].index])
    return neighbors


def generic_h_positions(heavy_pos, neighbor_positions, n_h, heavy_element="C"):
    """
    Generate approximate positions for n hydrogens attached to one heavy atom.

    This is intended only to provide valid initial coordinates for custom
    residue templates.  The subsequent OpenMM minimization relaxes these Hs.
    """
    import math
    import numpy as np

    heavy = _to_np3(heavy_pos)
    vectors = []
    for pos in neighbor_positions:
        v = _to_np3(pos) - heavy
        if np.linalg.norm(v) > 1e-8:
            vectors.append(_unit_vector(v))

    if vectors:
        axis = -_unit_vector(np.sum(vectors, axis=0))
    else:
        axis = np.array([1.0, 0.0, 0.0], dtype=float)

    element = str(heavy_element or "C").upper()
    if element == "N":
        bond_length_nm = 0.101
    elif element == "S":
        bond_length_nm = 0.134
    else:
        bond_length_nm = 0.109

    if n_h <= 1:
        return [_vec3_from_np(heavy + bond_length_nm * axis)]

    u, v = _orthonormal_basis(axis)

    # Use a tetrahedral-like distribution around the direction opposite to
    # existing heavy-atom bonds.  For n_h=2, the two hydrogens are separated in
    # the perpendicular plane; for n_h>=3, they form a staggered tripod.
    cos_theta = 1.0 / 3.0
    sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)

    positions = []
    for i in range(n_h):
        phi = 2.0 * math.pi * i / float(n_h)
        direction = cos_theta * axis + sin_theta * (math.cos(phi) * u + math.sin(phi) * v)
        positions.append(_vec3_from_np(heavy + bond_length_nm * direction))
    return positions


def add_custom_template_hydrogens_if_needed(new_topology, new_residue, atoms, new_positions, cyclic_type):
    """
    Add missing hydrogens for any custom residue defined in residue.xml.

    Previous versions only handled ACE/NME.  That fixes cap-template errors but
    still fails for CYSC/ASPA/LYSA/GLUA, because the input PDB hydrogens were
    removed and Modeller.addHydrogens() does not reliably know how to add Hs for
    these custom XML residues.
    """
    name = norm_res(new_residue.name)
    template_atoms = custom_residue_atoms(cyclic_type).get(name)
    if not template_atoms:
        return

    h_to_heavy = custom_residue_hydrogen_bonds(cyclic_type).get(name, {})

    # Special cases for caps: keep the more stable methyl/amide placement logic,
    # but derive the exact H names from XML.
    if name == "ACE":
        ca = atoms.get("CA") or atoms.get("CH3")
        c = atoms.get("C")
        if ca is None or c is None:
            return
        h_names = [h for h in ("HB1", "HB2", "HB3") if h in template_atoms and h not in atoms]
        h_positions = methyl_h_positions(new_positions[ca.index], new_positions[c.index])
        for h_name, h_pos in zip(h_names, h_positions):
            add_atom_if_missing(new_topology, new_residue, atoms, h_name, "H", h_pos, new_positions)
        return

    if name == "NME":
        ca = atoms.get("CA") or atoms.get("CH3")
        n = atoms.get("N")
        if ca is None or n is None:
            return

        methyl_h_names = [h for h in ("HB1", "HB2", "HB3") if h in template_atoms and h not in atoms]
        h_positions = methyl_h_positions(new_positions[ca.index], new_positions[n.index])
        for h_name, h_pos in zip(methyl_h_names, h_positions):
            add_atom_if_missing(new_topology, new_residue, atoms, h_name, "H", h_pos, new_positions)

        amide_h_name = "HN" if "HN" in template_atoms else ("H" if "H" in template_atoms else None)
        if amide_h_name is not None and amide_h_name not in atoms:
            import numpy as np
            n_pos = _to_np3(new_positions[n.index])
            ca_pos = _to_np3(new_positions[ca.index])
            fallback_anchor = n_pos + np.array([0.0, 0.0, 0.1], dtype=float)
            h_pos = amide_h_position(n_pos, ca_pos, fallback_anchor)
            add_atom_if_missing(new_topology, new_residue, atoms, amide_h_name, "H", h_pos, new_positions)
        return

    # Generic custom-residue case: CYSC, ASPA, LYSA, GLUA, etc.
    # Group missing H atoms by their bonded heavy atom as declared in XML.
    heavy_to_h = {}
    for h_name, heavy_names in h_to_heavy.items():
        if h_name in atoms:
            continue
        for heavy_name in heavy_names:
            if heavy_name in atoms:
                heavy_to_h.setdefault(heavy_name, []).append(h_name)
                break

    for heavy_name, h_names in heavy_to_h.items():
        heavy_atom = atoms.get(heavy_name)
        if heavy_atom is None:
            continue
        neighbor_positions = _heavy_atom_neighbor_positions(name, heavy_name, atoms, new_positions, cyclic_type)
        # Remove the hydrogens in this group from neighbor positions; they are
        # not present yet, but this keeps the logic safe if some Hs were already present.
        h_positions = generic_h_positions(
            new_positions[heavy_atom.index],
            neighbor_positions,
            len(h_names),
            heavy_element=(None if heavy_atom.element is None else heavy_atom.element.symbol),
        )
        for h_name, h_pos in zip(h_names, h_positions):
            add_atom_if_missing(new_topology, new_residue, atoms, h_name, "H", h_pos, new_positions)

def add_bond_once(topology, atom1, atom2, existing, required=True, context="bond"):
    if atom1 is None or atom2 is None:
        if required:
            raise ValueError(f"missing atom for {context}")
        return
    key = tuple(sorted((atom1.index, atom2.index)))
    if key not in existing:
        topology.addBond(atom1, atom2)
        existing.add(key)


def build_relax_topology(pdb, cyclic_type, ligand_chains, add_oxt=True, include_het=False, add_cap_h=True):
    _, cyclic_residues = get_ligand_cyclic_chain(
        pdb.topology,
        ligand_chains,
        cyclic_type,
        include_het=include_het,
    )
    special = set(cyclic_sites(cyclic_residues, cyclic_type))
    cyclic_old_residues = set(cyclic_residues)

    new_topology = openmm_app.Topology()
    new_topology.setPeriodicBoxVectors(pdb.topology.getPeriodicBoxVectors())
    new_positions = []
    old_positions = pdb.positions.value_in_unit(unit.nanometer)
    atom_map = {}
    residue_map = {}
    residue_atoms = {}
    old_bond_neighbors = {}

    for old_atom1, old_atom2 in pdb.topology.bonds():
        old_bond_neighbors.setdefault(old_atom1, []).append(old_atom2)
        old_bond_neighbors.setdefault(old_atom2, []).append(old_atom1)

    # Copy atoms, remove old hydrogens, add OXT for fragment C termini,
    # and split old PDB chains into OpenMM topology chains at peptide breaks.
    #
    # The chain split is not cosmetic.  OpenMM treats terminal residue variants
    # through Chain boundaries.  A residue such as SER after a missing loop
    # must be the first residue of a new Topology chain; otherwise it has the
    # atom set of SER but a non-template bond pattern.
    for old_chain in pdb.topology.chains():
        old_residues = list(old_chain.residues())
        entries = included_residue_entries(old_residues, include_het=include_het)
        new_chain = None
        prev_entry = None

        for entry_idx, (orig_idx, old_res) in enumerate(entries):
            next_entry = entries[entry_idx + 1] if entry_idx + 1 < len(entries) else None
            prev_old_res = None if prev_entry is None else prev_entry[1]
            next_old_res = None
            if next_entry is not None and adjacent_in_original_residue_list((orig_idx, old_res), next_entry):
                next_old_res = next_entry[1]

            # Start a new OpenMM chain at true fragment boundaries.  When include_het=False,
            # filtered HETATM residues also force a boundary, preventing artificial peptide
            # bonds across removed NAG/water/ion records.
            if prev_entry is None:
                start_new = True
            elif not adjacent_in_original_residue_list(prev_entry, (orig_idx, old_res)):
                start_new = True
            else:
                start_new = should_start_new_chain(prev_old_res, old_res)

            if start_new:
                # Reuse the same one-character chain id.  OpenMM terminal
                # handling depends on Chain objects, not on chain-id uniqueness.
                # PDB output will contain TER records between these fragments.
                new_chain = new_topology.addChain(old_chain.id)

            need_oxt = add_oxt and should_add_oxt(old_res, next_old_res, cyclic_old_residues)

            new_name = template_res_name(old_res, special, cyclic_type)
            new_res = new_topology.addResidue(new_name, new_chain, old_res.id, old_res.insertionCode)
            residue_map[old_res] = new_res
            residue_atoms[new_res] = {}

            for old_atom in old_res.atoms():
                if old_atom.element is not None and old_atom.element.name == "hydrogen":
                    continue

                old_atom_name = cap_atom_name_for_template(old_res, old_atom, old_bond_neighbors)
                if norm_res(old_res.name) in {"ACE", "NME"}:
                    old_atom_name = cap_atom_name_by_geometry(old_res, old_atom, old_positions, old_atom_name)
                atom_name = atom_name_for_template(new_name, old_atom_name)
                new_atom = new_topology.addAtom(atom_name, old_atom.element, new_res, old_atom.id)
                atom_map[old_atom] = new_atom
                residue_atoms[new_res][atom_name] = new_atom
                new_positions.append(old_positions[old_atom.index])

            if need_oxt:
                old_c = find_atom(old_res, "C")
                old_o = find_atom(old_res, "O")
                old_ca = find_atom(old_res, "CA")
                if old_c is None or old_o is None or old_ca is None:
                    raise ValueError(
                        f"cannot add OXT to {old_res.name} {old_res.chain.id}{old_res.id}: missing C/O/CA"
                    )

                oxt_atom = new_topology.addAtom(
                    "OXT",
                    openmm_app.Element.getBySymbol("O"),
                    new_res,
                    "OXT",
                )
                residue_atoms[new_res]["OXT"] = oxt_atom
                new_positions.append(
                    infer_oxt_position(
                        old_positions[old_c.index],
                        old_positions[old_o.index],
                        old_positions[old_ca.index],
                    )
                )

            if add_cap_h and norm_res(new_res.name) in custom_residue_atoms(cyclic_type):
                add_custom_template_hydrogens_if_needed(
                    new_topology,
                    new_res,
                    residue_atoms[new_res],
                    new_positions,
                    cyclic_type,
                )

            prev_entry = (orig_idx, old_res)

    existing = set()
    custom_bonds = custom_residue_bonds(cyclic_type)

    # Add custom residue-internal bonds from residue.xml/residue_thioether.xml.
    for residue, atoms in residue_atoms.items():
        for atom1_name, atom2_name in custom_bonds.get(residue.name, []):
            add_bond_once(
                new_topology,
                atoms.get(atom1_name),
                atoms.get(atom2_name),
                existing,
                required=False,
                context=f"custom residue bond {residue.name}:{atom1_name}-{atom2_name}",
            )

        # Add C-terminal OXT bond for receptor/protein fragments.
        if "OXT" in atoms:
            add_bond_once(
                new_topology,
                atoms.get("C"),
                atoms.get("OXT"),
                existing,
                required=True,
                context=f"OXT bond for {residue.name} {residue.chain.id}{residue.id}",
            )

        # Safety fallback for cap hydrogens.  These bonds should normally be
        # listed in residue.xml, but adding them once here makes the topology
        # robust when the input PDB had no CONECT records for caps.
        if norm_res(residue.name) == "ACE":
            for h_name in ("HB1", "HB2", "HB3"):
                if h_name in atoms:
                    add_bond_once(
                        new_topology,
                        atoms.get("CA"),
                        atoms.get(h_name),
                        existing,
                        required=False,
                        context=f"ACE methyl bond {h_name}",
                    )
        elif norm_res(residue.name) == "NME":
            for h_name in ("HB1", "HB2", "HB3"):
                if h_name in atoms:
                    add_bond_once(
                        new_topology,
                        atoms.get("CA"),
                        atoms.get(h_name),
                        existing,
                        required=False,
                        context=f"NME methyl bond {h_name}",
                    )
            if "HN" in atoms:
                add_bond_once(
                    new_topology,
                    atoms.get("N"),
                    atoms.get("HN"),
                    existing,
                    required=False,
                    context="NME amide N-HN bond",
                )
            if "H" in atoms:
                add_bond_once(
                    new_topology,
                    atoms.get("N"),
                    atoms.get("H"),
                    existing,
                    required=False,
                    context="NME amide N-H bond",
                )

    # Preserve trusted source bonds: residue-internal standard bonds, plus receptor disulfides.
    for old_atom1, old_atom2 in pdb.topology.bonds():
        if old_atom1 not in atom_map or old_atom2 not in atom_map:
            continue

        same_residue = old_atom1.residue == old_atom2.residue
        disulfide = old_atom1.name == "SG" and old_atom2.name == "SG"
        new_res = atom_map[old_atom1].residue

        trusted_standard_bond = same_residue and new_res.name not in custom_bonds
        trusted_receptor_disulfide = (
            disulfide
            and old_atom1.residue not in special
            and old_atom2.residue not in special
        )

        if trusted_standard_bond or trusted_receptor_disulfide:
            add_bond_once(
                new_topology,
                atom_map[old_atom1],
                atom_map[old_atom2],
                existing,
                context="trusted source bond",
            )

    # Rebuild peptide bonds only across truly consecutive peptide residues.
    # This avoids connecting receptor fragments across missing loops or into HETATM groups.
    for old_chain in pdb.topology.chains():
        old_residues = list(old_chain.residues())
        entries = included_residue_entries(old_residues, include_het=include_het)
        for entry1, entry2 in zip(entries[:-1], entries[1:]):
            if not adjacent_in_original_residue_list(entry1, entry2):
                continue
            _, res1 = entry1
            _, res2 = entry2
            if not is_consecutive_peptide_residue(res1, res2):
                continue

            add_bond_once(
                new_topology,
                atom_map.get(find_atom(res1, "C")),
                atom_map.get(find_atom(res2, "N")),
                existing,
                required=False,
                context=f"peptide bond {res1.name}{res1.id}-{res2.name}{res2.id}",
            )

    # Add the intended cyclic bond for the generated cyclic ligand.
    new_special = [residue_map[res] for res in cyclic_sites(cyclic_residues, cyclic_type)]
    if cyclic_type == "headtail":
        add_bond_once(
            new_topology,
            find_atom(new_special[-1], "C"),
            find_atom(new_special[0], "N"),
            existing,
            context="head-to-tail cyclic bond",
        )
    elif cyclic_type == "disulf":
        add_bond_once(
            new_topology,
            find_atom(new_special[0], "SG"),
            find_atom(new_special[1], "SG"),
            existing,
            context="disulfide cyclic bond",
        )
    elif cyclic_type == "thioether":
        add_bond_once(
            new_topology,
            find_atom(new_special[0], "CA"),
            find_atom(new_special[1], "SG"),
            existing,
            context="thioether cyclic bond",
        )
    elif cyclic_type == "isopep":
        res1_name, res2_name = new_special[0].name, new_special[1].name
        lys_res = new_special[0] if res1_name == "LYSA" else new_special[1]
        asp_res = new_special[0] if res1_name == "ASPA" else new_special[1]
        if res1_name == res2_name:
            raise ValueError("isopeptide requires one LYS/LYX and one ASP/ASX")
        add_bond_once(
            new_topology,
            find_atom(lys_res, "NZ"),
            find_atom(asp_res, "CG"),
            existing,
            context="isopeptide cyclic bond",
        )

    return new_topology, unit.Quantity(new_positions, unit.nanometer)


class ForceFieldMinimizer:
    def __init__(
        self,
        cyclic_type,
        platform="CPU",
        stiffness=10.0,
        max_iterations=0,
        tolerance=2.39,
        add_oxt=True,
        include_het=False,
        add_cap_h=True,
        ligand_chains=None,
        static_receptor=False,
        crop_receptor=False,
        crop_distance=20.0,
    ):
        load_openmm()
        self.cyclic_type = cyclic_type
        self.platform = platform
        self.stiffness = stiffness * unit.kilocalories_per_mole / (unit.angstroms ** 2)
        self.max_iterations = max_iterations
        self.tolerance = tolerance * unit.kilojoules_per_mole / unit.nanometer
        self.add_oxt = add_oxt
        self.include_het = include_het
        self.add_cap_h = add_cap_h
        self.ligand_chains = parse_chain_ids(ligand_chains)
        if not self.ligand_chains:
            raise ValueError("ligand_chain is required")
        self.static_receptor = static_receptor
        self.crop_receptor = crop_receptor
        self.crop_distance = float(crop_distance)
        if self.crop_receptor and not self.static_receptor:
            raise ValueError("crop_receptor requires static_receptor")
        self.force_field = openmm_app.ForceField("charmm36.xml", residue_xml(cyclic_type))

    def minimize_file(self, input_path, output_path):
        source_pdb = openmm_app.PDBFile(input_path)
        topology, positions = fix_receptor_only(
            source_pdb,
            self.ligand_chains,
            crop_receptor=self.crop_receptor,
            crop_distance=self.crop_distance,
        )
        pdb_text = topology_to_pdb_string(topology, positions)
        pdb = openmm_app.PDBFile(io.StringIO(pdb_text))
        topology, positions = build_relax_topology(
            pdb,
            self.cyclic_type,
            self.ligand_chains,
            add_oxt=self.add_oxt,
            include_het=self.include_het,
            add_cap_h=self.add_cap_h,
        )

        modeller = openmm_app.Modeller(topology, positions)
        try:
            modeller.addHydrogens(self.force_field)
        except Exception as exc:
            raise RuntimeError(annotate_openmm_error(exc, modeller.topology, input_path)) from exc

        try:
            system = self.force_field.createSystem(modeller.topology, constraints=None)
        except Exception as exc:
            raise RuntimeError(annotate_openmm_error(exc, modeller.topology, input_path)) from exc
        if self.static_receptor:
            ligand_chains = set(self.ligand_chains)
            for atom in modeller.topology.atoms():
                if atom.residue.chain.id not in ligand_chains and not is_hydrogen(atom):
                    system.setParticleMass(atom.index, 0.0 * unit.dalton)
        restraint = openmm.CustomExternalForce("0.5 * k * ((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
        restraint.addGlobalParameter("k", self.stiffness)
        for name in ("x0", "y0", "z0"):
            restraint.addPerParticleParameter(name)

        for atom in modeller.topology.atoms():
            if atom.element is not None and atom.element.name != "hydrogen":
                restraint.addParticle(atom.index, modeller.positions[atom.index])
        system.addForce(restraint)

        integrator = openmm.LangevinIntegrator(0, 0.01, 0.0)
        platform = openmm.Platform.getPlatformByName(self.platform)
        if self.platform == "CPU":
            platform.setPropertyDefaultValue("Threads", "1")

        simulation = openmm_app.Simulation(modeller.topology, system, integrator, platform)
        simulation.context.setPositions(modeller.positions)
        state = simulation.context.getState(getEnergy=True)
        e_init = state.getPotentialEnergy().value_in_unit(ENERGY)

        simulation.minimizeEnergy(maxIterations=self.max_iterations, tolerance=self.tolerance)
        state = simulation.context.getState(getEnergy=True, getPositions=True)
        e_final = state.getPotentialEnergy().value_in_unit(ENERGY)

        output_topology, output_positions = full_length_heavy_atom_output(
            source_pdb.topology,
            source_pdb.positions,
            simulation.topology,
            state.getPositions(),
            self.ligand_chains,
        )
        out = io.StringIO()
        openmm_app.PDBFile.writeFile(output_topology, output_positions, out, keepIds=True)
        lines = out.getvalue().splitlines()
        lines.insert(1, f"REMARK   1  FINAL ENERGY:   {e_final:.3f} KCAL/MOL")
        lines.insert(1, f"REMARK   1  INITIAL ENERGY: {e_init:.3f} KCAL/MOL")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as handle:
            handle.write("\n".join(lines) + "\n")


def pdb_files(input_dir):
    for root, _, files in os.walk(input_dir):
        for filename in sorted(files):
            if filename.lower().endswith(".pdb"):
                yield os.path.join(root, filename)


def relaxed_output_path(input_path, input_dir, output_dir):
    rel_path = os.path.relpath(input_path, input_dir)
    rel_dir, filename = os.path.split(rel_path)
    base, ext = os.path.splitext(filename)
    return os.path.join(output_dir, rel_dir, f"{base}_relaxed{ext}")


def chunk_list(items, n_chunks):
    n_chunks = max(1, min(n_chunks, len(items)))
    chunks = [[] for _ in range(n_chunks)]
    for i, item in enumerate(items):
        chunks[i % n_chunks].append(item)
    return [chunk for chunk in chunks if chunk]


def relax_worker(
    tasks,
    cyclic_type,
    platform,
    add_oxt,
    include_het,
    add_cap_h,
    ligand_chain,
    static_receptor,
    crop_receptor,
    crop_distance,
    queue,
):
    try:
        minimizer = ForceFieldMinimizer(
            cyclic_type,
            platform=platform,
            add_oxt=add_oxt,
            include_het=include_het,
            add_cap_h=add_cap_h,
            ligand_chains=ligand_chain,
            static_receptor=static_receptor,
            crop_receptor=crop_receptor,
            crop_distance=crop_distance,
        )
    except Exception as exc:
        for input_path, _ in tasks:
            queue.put(("failed", input_path, f"failed to initialize minimizer: {exc}"))
        queue.put(("done",))
        return

    for input_path, output_path in tasks:
        try:
            minimizer.minimize_file(input_path, output_path)
            queue.put(("ok", input_path, ""))
        except Exception as exc:
            queue.put(("failed", input_path, str(exc)))
    queue.put(("done",))


def run_relax_tasks(
    tasks,
    cyclic_type,
    platform,
    num_processors,
    add_oxt=True,
    include_het=False,
    add_cap_h=True,
    ligand_chain=None,
    static_receptor=False,
    crop_receptor=False,
    crop_distance=20.0,
):
    ok = failed = 0
    if num_processors <= 1:
        minimizer = ForceFieldMinimizer(
            cyclic_type,
            platform=platform,
            add_oxt=add_oxt,
            include_het=include_het,
            add_cap_h=add_cap_h,
            ligand_chains=ligand_chain,
            static_receptor=static_receptor,
            crop_receptor=crop_receptor,
            crop_distance=crop_distance,
        )
        for input_path, output_path in progress(tasks, desc="relax"):
            try:
                minimizer.minimize_file(input_path, output_path)
                ok += 1
            except Exception as exc:
                failed += 1
                print(f"failed {input_path}: {exc}")
        return ok, failed

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    processes = []
    for chunk in chunk_list(tasks, num_processors):
        process = ctx.Process(
            target=relax_worker,
            args=(
                chunk,
                cyclic_type,
                platform,
                add_oxt,
                include_het,
                add_cap_h,
                ligand_chain,
                static_receptor,
                crop_receptor,
                crop_distance,
                queue,
            ),
        )
        process.daemon = False
        process.start()
        processes.append(process)

    done_workers = 0
    tqdm = get_tqdm()
    pbar = tqdm(total=len(tasks), desc="relax") if tqdm is not None else None
    try:
        while done_workers < len(processes):
            message = queue.get()
            tag = message[0]
            if tag == "done":
                done_workers += 1
                continue
            if tag == "ok":
                ok += 1
            else:
                failed += 1
                print(f"failed {message[1]}: {message[2]}")
            if pbar is not None:
                pbar.update(1)
    finally:
        if pbar is not None:
            pbar.close()

    for process in processes:
        process.join()
    return ok, failed


def main():
    parser = argparse.ArgumentParser(description="Relax generated cyclic peptide PDBs with OpenMM. Fragment-aware topology rebuild with OXT/N-terminal handling and optional HETATM filtering.")
    parser.add_argument("-i", "--input", required=True, help="input directory of PDB files")
    parser.add_argument("-o", "--output", required=True, help="output directory for relaxed PDB files")
    parser.add_argument("--type", required=True, choices=["headtail", "disulf", "thioether", "isopep"])
    parser.add_argument(
        "--ligand_chain",
        required=True,
        help="chain id of the generated cyclic ligand",
    )
    parser.add_argument("--platform", choices=["CPU", "CUDA"], default="CPU")
    parser.add_argument("-p", "--num_processors", type=int, default=1)
    parser.add_argument(
        "--static_receptor",
        action="store_true",
        help="set atom mass to 0 for non-ligand heavy atoms to keep the receptor fixed during minimization",
    )
    parser.add_argument(
        "--crop_receptor",
        action="store_true",
        help="crop receptor to a CA-distance shell around the ligand; requires --static_receptor",
    )
    parser.add_argument(
        "--crop_distance",
        type=float,
        default=20.0,
        help="CA-distance shell in Angstrom for --crop_receptor",
    )
    parser.add_argument(
        "--no_add_oxt",
        action="store_true",
        help="disable automatic OXT addition for protein-fragment C termini",
    )
    parser.add_argument(
        "--include_HET",
        action="store_true",
        help=(
            "keep non-standard HETATM residues such as NAG during OpenMM relaxation. "
            "By default, all HETATM residues are removed except ACE/NME peptide caps."
        ),
    )
    parser.add_argument(
        "--no_add_cap_h",
        action="store_true",
        help="disable manual addition of missing ACE/NME hydrogens",
    )
    args = parser.parse_args()
    if args.crop_receptor and not args.static_receptor:
        parser.error("--crop_receptor requires --static_receptor")

    load_openmm()
    os.makedirs(args.output, exist_ok=True)
    paths = list(pdb_files(args.input))
    tasks = [
        (input_path, relaxed_output_path(input_path, args.input, args.output))
        for input_path in paths
    ]
    ok, failed = run_relax_tasks(
        tasks,
        args.type,
        args.platform,
        max(1, args.num_processors),
        add_oxt=(not args.no_add_oxt),
        include_het=args.include_HET,
        add_cap_h=(not args.no_add_cap_h),
        ligand_chain=args.ligand_chain,
        static_receptor=args.static_receptor,
        crop_receptor=args.crop_receptor,
        crop_distance=args.crop_distance,
    )

    print(f"done: {ok}/{len(tasks)} relaxed, {failed} failed")


if __name__ == "__main__":
    main()
