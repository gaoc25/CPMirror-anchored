#!/usr/bin/python
# -*- coding:utf-8 -*-
from typing import Optional, List

from ..utils import recur_index, is_standard_aa
from ..vocab import VOCAB
from ..hierarchy import Complex, Molecule, Block, Atom, BondType
from .. import const


CAP_ALIASES = {
    '255': 'ACE',
    '275': 'NME',
}


def _add_adjacency(adjacency, start_id, end_id):
    if start_id not in adjacency:
        adjacency[start_id] = []
    if end_id not in adjacency:
        adjacency[end_id] = []
    adjacency[start_id].append(end_id)
    adjacency[end_id].append(start_id)


def _bond_adjacency(cplx, explict_bonds, ignored_existing_bond_chains):
    adjacency = {}
    for bond in cplx.bonds:
        if cplx[bond.index1[0]].id in ignored_existing_bond_chains:
            continue
        if cplx[bond.index2[0]].id in ignored_existing_bond_chains:
            continue
        _add_adjacency(adjacency, bond.index1, bond.index2)
    if explict_bonds is not None:
        for start_id, end_id, _ in explict_bonds:
            _add_adjacency(adjacency, start_id, end_id)
    return adjacency


def _cap_atom_name(cplx, atom_id, atom, block_name, adjacency):
    block_name = CAP_ALIASES.get(block_name, block_name)
    if block_name == 'ACE':
        if atom.element == 'O':
            return 'O'
        if atom.element == 'C':
            for neighbor_id in adjacency.get(atom_id, []):
                neighbor_atom = recur_index(cplx, neighbor_id)
                if neighbor_atom.element == 'O' or (neighbor_id[:-1] != atom_id[:-1] and neighbor_atom.name == 'N'):
                    return 'C'
            return 'CH3'
    if block_name == 'NME':
        if atom.element == 'N':
            return 'N'
        if atom.element == 'C':
            return 'CH3'
    return atom.name


def _unique_hetatm_name(atom_name, atom_element, used_names):
    atom_name = str(atom_name).strip() or str(atom_element).strip() or 'X'
    if atom_name not in used_names:
        used_names[atom_name] = 1
        return atom_name[:4]

    used_names[atom_name] += 1
    base = str(atom_element).strip() or atom_name[0]
    for idx in range(used_names[atom_name], 100):
        candidate = f'{base}{idx}'[:4]
        if candidate not in used_names:
            used_names[candidate] = 1
            return candidate
    return atom_name[:4]


def _is_peptide_bond(cplx, start_id, end_id, bond_type):
    start_block, end_block = recur_index(cplx, start_id[:-1]), recur_index(cplx, end_id[:-1])
    start_atom, end_atom = recur_index(cplx, start_id), recur_index(cplx, end_id)

    both_aa = is_standard_aa(start_block.name) and is_standard_aa(end_block.name)
    single_bond = bond_type == BondType.SINGLE

    if not (both_aa and single_bond): return False

    # sequence distance
    seq_dist = end_block.id[0] - start_block.id[0]
    if seq_dist == 0: # same position id. different insertion code
        start_iccode = start_block.id[1]
        end_iccode = end_block.id[1]
        if start_iccode == '': start_iccode = chr(ord('A') - 1)
        if end_iccode == '': end_iccode = chr(ord('A') - 1)
        seq_dist = ord(end_iccode) - ord(start_iccode)
    if abs(seq_dist) != 1: return False # not consecutive
    if seq_dist == -1: start_atom, end_atom = end_atom, start_atom  # swap

    return start_atom.name == 'C' and end_atom.name == 'N'


def _format_conect_records(atom_number, neighbor_numbers):
    """
    Format PDB CONECT records using fixed 5-column atom serial fields.

    PDB CONECT is column-based: record name in columns 1-6, then
    5-character atom serial fields.  Do NOT insert extra spaces between
    fields, otherwise serials >= 10000 can be mis-parsed by strict readers.
    """
    if atom_number > 99999:
        raise ValueError(f"PDB atom serial exceeds 99999: {atom_number}. Use mmCIF instead.")

    unique_neighbors = []
    seen_neighbors = set()
    for n in neighbor_numbers:
        if n in seen_neighbors:
            continue
        if n > 99999:
            raise ValueError(f"PDB atom serial exceeds 99999: {n}. Use mmCIF instead.")
        seen_neighbors.add(n)
        unique_neighbors.append(n)

    lines = []
    # PDB allows up to four bonded atom serials in one CONECT record.
    for offset in range(0, len(unique_neighbors), 4):
        chunk = unique_neighbors[offset:offset + 4]
        lines.append('CONECT' + f'{atom_number:5d}' + ''.join(f'{n:5d}' for n in chunk) + '\n')
    return lines


def complex_to_pdb(
        cplx: Complex,
        pdb_path: str,
        selected_chains: Optional[List[str]]=None,
        title: Optional[str]=None,
        explict_bonds: Optional[List[tuple]]=None,
        ignored_existing_bond_chains: Optional[List[str]]=None,
        write_conect: bool=True,
        preserve_hetatm_bonds: bool=True
    ):
    '''
        Args:
            cplx: Complex, the complex to written into pdb file
            pdb_path: str, output path
            selected_chains: list of chain ids to write
            title: the title of the pdb file
            explict_bonds: list of bonds to write as CONECT (each bond is represented as (id1, id2, bond_type)).
                The bond_type will be ignored as pdb do not record such information. The id1 and id2 should be
                provided as numerical ids, e.g. (0, 10, 1) means the atom at cplx[0][10][1].
            ignored_existing_bond_chains: chain ids whose original cplx.bonds should not be written.
                Use this when those chains were overwritten and their original atom indexes/bonds are stale.
            write_conect: whether to write CONECT records.
            preserve_hetatm_bonds: whether to write source bonds involving HETATM records.
                Set this to False for generated chains if cplx.bonds may contain stale indices,
                and pass only the intended new covalent bonds through explict_bonds.
    '''
    fout = open(pdb_path, 'w')
    if title is not None: fout.write(f'TITLE     {title.upper()}\n')
    mol: Molecule = None
    block: Block = None
    atom: Atom = None
    atom_number = 1
    id2atom_number = {}
    id2is_hetatm = {}
    ignored_existing_bond_chains = set(ignored_existing_bond_chains or [])
    if selected_chains is None:
        selected_chains = [mol.id for mol in cplx]
    else:
        selected_chains = set(selected_chains)
    adjacency = _bond_adjacency(cplx, explict_bonds, ignored_existing_bond_chains)
    for i, mol in enumerate(cplx): # chain
        if mol.id not in selected_chains: continue
        for j, block in enumerate(mol):
            block_name = block.name
            if block_name not in const.AA_GEOMETRY: # fragments
                atom_mark = 'HETATM'
                block_name = VOCAB.abrv_to_symbol(block_name).replace('f', '')[-3:]
            else:
                atom_mark = 'ATOM  '
            insert_code = block.id[1]
            if 'original_name' in block.properties:
                block_name = block.properties['original_name']
                insert_code = ''.join([s for s in insert_code if not s.isdigit()])
            if insert_code.isdigit(): insert_code = chr(ord('A') + int(insert_code))
            # sometimes fragment will lead to insert code like A0, A1 if the residue already has one insert code.
            # As pdb only permit single insert code, we manually let the second digit occupy a space following the insert code.
            # Therefore the insert code need to be left-justed instead of right-justed
            insert_code = insert_code.ljust(2)  
            used_hetatm_names = {}
            for k, atom in enumerate(block):
                if atom_number > 99999:
                    raise ValueError(f"PDB atom serial exceeds 99999: {atom_number}. Use mmCIF instead.")
                atom_name = atom.name
                if atom_mark == 'HETATM':
                    atom_name = _cap_atom_name(cplx, (i, j, k), atom, block_name, adjacency)
                    atom_name = _unique_hetatm_name(atom_name, atom.element, used_hetatm_names)
                occupancy = atom.get_property('occupancy', 1.0)
                bfactor = atom.get_property('bfactor', 0.0)
                fout.write(''.join([
                    atom_mark,                                  # 1-6, ATOM, or HETATM
                    str(atom_number).rjust(5),                  # 7-11, atom serial number
                    ' ',                                        # 12
                    atom_name.ljust(4),                         # 13-16, atom name
                    ' ',                                        # 17, alternate location indicator
                    block_name.rjust(3),                        # 18-20, residue name
                    ' ',                                        # 21
                    mol.id[0].strip(),                          # 22, chain identifier
                    str(block.id[0]).rjust(4),                  # 23-26, residue sequence number
                    insert_code,                                # 27-28, code for insertions of residues, 28 for illegal digits generated by fragmentation
                    '  ',                                       # 29-30
                    str(round(atom.coordinate[0], 3)).rjust(8), # 31-38, X orthogonal \AA coordinate
                    str(round(atom.coordinate[1], 3)).rjust(8), # 39-46, X orthogonal \AA coordinate
                    str(round(atom.coordinate[2], 3)).rjust(8), # 47-54, X orthogonal \AA coordinate
                    str(round(occupancy, 2)).rjust(6),          # 55-60, occupancy
                    str(round(bfactor, 2)).rjust(6),            # 61-66, temperature factor
                    ' ' * 6,                                    # 67-72
                    ' ' * 4,                                    # 73-76, segment identifier
                    atom.element.rjust(2),                      # 77-78, element symbol
                    ' ' * 2,                                    # 79-80, charge
                    '\n'
                ]))
                id2atom_number[(i, j, k)] = atom_number
                id2is_hetatm[(i, j, k)] = atom_mark == 'HETATM'
                atom_number += 1
        fout.write(''.join([
            'TER ',                                     # 1-4, TER
            ' ' * 2,                                    # 5-6
            str(atom_number).rjust(5),                  # 7-11, atom serial number
            ' ',                                        # 12
            ''.ljust(4),                                # 13-16, atom name
            ' ',                                        # 17, alternate location indicator
            block_name.rjust(3),                        # 18-20, residue name (last block)
            ' ',                                        # 21
            mol.id[0],                                  # 22, chain identifier
            str(block.id[0]).rjust(4),                  # 23-26, residue sequence number
            insert_code,                                # 27, code for insertions of residues
            '\n'
        ]))
    # write bonds that PDB needs to preserve explicitly:
    # generated/custom explicit bonds, plus source bonds involving HETATM records.
    selected_bonds = []
    if write_conect and preserve_hetatm_bonds:
        for bond in cplx.bonds:
            start_id, end_id = bond.index1, bond.index2
            if cplx[start_id[0]].id in ignored_existing_bond_chains:
                continue
            if cplx[end_id[0]].id in ignored_existing_bond_chains:
                continue
            if start_id not in id2atom_number or end_id not in id2atom_number:
                continue
            if id2is_hetatm[start_id] or id2is_hetatm[end_id]:
                selected_bonds.append((start_id, end_id, bond.bond_type))
    if write_conect and explict_bonds is not None:
        selected_bonds.extend(explict_bonds)

    if write_conect and len(selected_bonds) > 0:
        bonds = {}
        seen = set()
        for start_id, end_id, bond_type in selected_bonds:
            if start_id not in id2atom_number or end_id not in id2atom_number:
                continue
            if _is_peptide_bond(cplx, start_id, end_id, bond_type): continue    # PDB do not record normal peptide bond
            bond_key = tuple(sorted((start_id, end_id)))
            if bond_key in seen:
                continue
            seen.add(bond_key)
            start_atom_number = id2atom_number[start_id]
            end_atom_number = id2atom_number[end_id]
            if start_atom_number not in bonds: bonds[start_atom_number] = []
            if end_atom_number not in bonds: bonds[end_atom_number] = []
            bonds[start_atom_number].append(end_atom_number)
            bonds[end_atom_number].append(start_atom_number)
        for atom_number in sorted(bonds):
            for line in _format_conect_records(atom_number, sorted(bonds[atom_number])):
                fout.write(line)
    
    fout.close()
