#!/usr/bin/python
# -*- coding:utf-8 -*-
import os
import io
import pdbfixer
import openmm
from openmm import app as openmm_app
from openmm import unit
import argparse
import multiprocessing as mp
from tqdm import tqdm

ENERGY = unit.kilocalories_per_mole
LENGTH = unit.angstroms

custom_xml = os.path.abspath(os.path.join(os.path.dirname(__file__), 'residue_thioether.xml'))
charmm36_xml = os.path.abspath(os.path.join(os.path.dirname(__file__), 'charmm36.xml'))
TARGET_CHAIN_ID = 'B'


def _is_in_the_range(res_id, selected_residues):
    '''
        Args:
            res_id: e.g. ('A', (19, ''))
            selected_residues: list of res_id
    '''
    selected = {}
    for chain_id, sel_res_id in selected_residues:
        selected[(chain_id, tuple(sel_res_id))] = True
    insert_code = res_id[1][-1].strip()
    res_id = (res_id[0], (res_id[1][0], insert_code))
    return res_id in selected_residues


class ForceFieldMinimizer(object):

    def __init__(self, stiffness=10.0, max_iterations=0, tolerance=2.39, platform='CUDA', debug=False):
        super().__init__()
        self.stiffness = stiffness * unit.kilojoules_per_mole / unit.nanometer / (unit.angstroms ** 2)
        self.max_iterations = max_iterations
        self.tolerance = tolerance * unit.kilojoules_per_mole / unit.nanometer
        assert platform in ('CUDA', 'CPU')
        self.platform = platform
        self.debug = debug

    def _fix(self, pdb_str):
        fixer = pdbfixer.PDBFixer(pdbfile=io.StringIO(pdb_str))
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()

        fixer.findMissingResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms(seed=0)
        fixer.addMissingHydrogens()

        out_handle = io.StringIO()
        openmm_app.PDBFile.writeFile(fixer.topology, fixer.positions, out_handle, keepIds=True)
        return out_handle.getvalue()

    def _parse_atom_records(self, pdb_str):
        atom_records = []
        for line in pdb_str.splitlines():
            if line.startswith('ATOM') or line.startswith('HETATM'):
                atom_serial = int(line[6:11])
                atom_name = line[12:16].strip()
                res_name = line[17:20].strip()
                chain_id = line[21].strip()
                res_seq = line[22:26].strip()
                ins_code = line[26].strip()
                residue_key = (chain_id, res_seq, ins_code)
                atom_records.append({
                    'line': line,
                    'serial': atom_serial,
                    'atom_name': atom_name,
                    'res_name': res_name,
                    'chain_id': chain_id,
                    'res_seq': res_seq,
                    'ins_code': ins_code,
                    'residue_key': residue_key,
                })
        return atom_records


    def _get_target_chain_residues_in_order(self, pdb_str):
        atom_records = self._parse_atom_records(pdb_str)
        residues = []
        seen = set()
        for rec in atom_records:
            if rec['chain_id'] != TARGET_CHAIN_ID:
                continue
            key = (rec['residue_key'], rec['res_name'])
            if key not in seen:
                seen.add(key)
                residues.append({
                    'residue_key': rec['residue_key'],
                    'res_name': rec['res_name'],
                })
        return residues

    def _build_conect_map(self, pdb_str):
        conect_map = {}
        for line in pdb_str.splitlines():
            if not line.startswith('CONECT'):
                continue
            tokens = line.split()
            if len(tokens) < 3:
                continue
            try:
                src = int(tokens[1])
                dsts = [int(x) for x in tokens[2:]]
            except ValueError:
                continue
            conect_map.setdefault(src, set())
            for dst in dsts:
                conect_map[src].add(dst)
                conect_map.setdefault(dst, set()).add(src)
        return conect_map

    def _remove_atom_and_related_conect(self, pdb_str, target_serial):
        """
        Remove one ATOM/HETATM record by serial number, and remove/update
        any CONECT records referencing that serial.
        """
        lines = pdb_str.splitlines()
        new_lines = []

        for line in lines:
            if line.startswith('ATOM') or line.startswith('HETATM'):
                atom_serial = int(line[6:11])
                if atom_serial == target_serial:
                    continue
                new_lines.append(line)

            elif line.startswith('CONECT'):
                tokens = line.split()
                if len(tokens) < 2:
                    continue
                try:
                    serials = [int(x) for x in tokens[1:]]
                except ValueError:
                    new_lines.append(line)
                    continue

                src = serials[0]
                dsts = serials[1:]

                if src == target_serial:
                    continue

                new_dsts = [x for x in dsts if x != target_serial]
                if len(new_dsts) == 0:
                    continue

                new_line = 'CONECT ' + ' '.join(str(x) for x in [src] + new_dsts)
                new_lines.append(new_line)

            else:
                new_lines.append(line)

        return '\n'.join(new_lines) + '\n'

    def _remove_terminal_end(self, pdb_str):
        lines = pdb_str.splitlines()
        while len(lines) > 0 and lines[-1].strip() in ('END', 'ENDMDL'):
            lines.pop()
        return '\n'.join(lines) + '\n'

    def _append_final_end(self, pdb_str):
        lines = pdb_str.splitlines()
        if len(lines) == 0 or lines[-1].strip() != 'END':
            lines.append('END')
        return '\n'.join(lines) + '\n'

    def _find_atom_serial(self, atom_records, chain_id, residue_key, res_name, atom_name):
        for rec in atom_records:
            if (
                rec['chain_id'] == chain_id
                and rec['residue_key'] == residue_key
                and rec['res_name'] == res_name
                and rec['atom_name'] == atom_name
            ):
                return rec['serial']
        return None

    def _find_atom_record(self, atom_records, serial):
        for rec in atom_records:
            if rec['serial'] == serial:
                return rec
        return None

    def _debug_print_residue_bonds_by_records(self, pdb_str, target_residue, stage='', label=''):
        atom_records = self._parse_atom_records(pdb_str)
        serial_to_atom = {rec['serial']: rec for rec in atom_records}
        conect_map = self._build_conect_map(pdb_str)
        target_atoms = [
            rec for rec in atom_records
            if rec['chain_id'] == TARGET_CHAIN_ID
            and rec['residue_key'] == target_residue['residue_key']
            and rec['res_name'] == target_residue['res_name']
        ]

        all_conect_lines = [line for line in pdb_str.splitlines() if line.startswith('CONECT')]
        print(f"\n[DEBUG] {stage} {label} residue by PDB records")
        print(f"[DEBUG] {stage} Residue key: {target_residue['residue_key']} name={target_residue['res_name']}")
        print(f"[DEBUG] {stage} Total CONECT lines in current pdb_str: {len(all_conect_lines)}")

        for rec in target_atoms:
            neighbors = sorted(conect_map.get(rec['serial'], set()))
            if len(neighbors) == 0:
                neighbor_str = '(none)'
            else:
                parts = []
                for nb in neighbors:
                    nb_rec = serial_to_atom.get(nb)
                    if nb_rec is None:
                        parts.append(f'{nb}(unknown)')
                    else:
                        parts.append(
                            f"{nb}({nb_rec['res_name']}:{nb_rec['chain_id']}:{nb_rec['res_seq']}:{nb_rec['atom_name']})"
                        )
                neighbor_str = ', '.join(parts)
            print(
                f"[DEBUG] {stage} atom serial={rec['serial']:>5} atom={rec['atom_name']:<4} bonded_by_CONECT: {neighbor_str}"
            )

        target_serials = {rec['serial'] for rec in target_atoms}
        relevant_lines = []
        for line in all_conect_lines:
            toks = line.split()
            try:
                nums = [int(x) for x in toks[1:]]
            except ValueError:
                continue
            if any(n in target_serials for n in nums):
                relevant_lines.append(line)
        if relevant_lines:
            print(f"[DEBUG] {stage} Raw CONECT lines involving target residue:")
            for line in relevant_lines:
                print(f"[DEBUG] {stage}   {line}")
        else:
            print(f"[DEBUG] {stage} Raw CONECT lines involving target residue: (none)")
        print()


    def _debug_print_target_chain_first_ACE_bonds(self, pdb_str, stage=''):
        residues = self._get_target_chain_residues_in_order(pdb_str)
        if len(residues) == 0:
            print(f'[DEBUG] {stage} Chain {TARGET_CHAIN_ID} not found.')
            return
        first_res = residues[0]
        if first_res['res_name'] != 'ACE':
            print(f"[DEBUG] {stage} First residue of chain {TARGET_CHAIN_ID} is {first_res['res_name']}, not ACE.")
            return
        self._debug_print_residue_bonds_by_records(
            pdb_str,
            first_res,
            stage=stage,
            label=f'First ACE in chain {TARGET_CHAIN_ID}',
        )


    def _debug_print_target_chain_penultimate_CYS_bonds(self, pdb_str, stage=''):
        residues = self._get_target_chain_residues_in_order(pdb_str)
        if len(residues) < 2:
            print(f'[DEBUG] {stage} Chain {TARGET_CHAIN_ID} has fewer than 2 residues.')
            return
        penultimate_res = residues[-2]
        if penultimate_res['res_name'] != 'CYS':
            print(f"[DEBUG] {stage} Penultimate residue of chain {TARGET_CHAIN_ID} is {penultimate_res['res_name']}, not CYS.")
            return
        self._debug_print_residue_bonds_by_records(
            pdb_str,
            penultimate_res,
            stage=stage,
            label=f'Penultimate CYS in chain {TARGET_CHAIN_ID}',
        )

    def _get_pdb_string(self, topology, positions):
        out_handle = io.StringIO()
        openmm_app.PDBFile.writeFile(topology, positions, out_handle, keepIds=True)
        return out_handle.getvalue()

    def _debug_print_topology_residue_bonds(self, topology, target_chain_id, target_res_index_in_chain, stage='', label=''):
        target_chain = None
        for chain in topology.chains():
            if chain.id == target_chain_id:
                target_chain = chain
                break
        if target_chain is None:
            print(f'[TOPO-DEBUG] {stage} Chain {target_chain_id} not found in topology.')
            return

        residues = list(target_chain.residues())
        if target_res_index_in_chain < 0 or target_res_index_in_chain >= len(residues):
            print(f'[TOPO-DEBUG] {stage} Chain {target_chain_id} residue index {target_res_index_in_chain} out of range.')
            return

        target_res = residues[target_res_index_in_chain]
        bond_map = {}
        for a1, a2 in topology.bonds():
            bond_map.setdefault(a1.index, []).append(a2)
            bond_map.setdefault(a2.index, []).append(a1)

        print(f"\n[TOPO-DEBUG] {stage} {label} by OpenMM topology")
        print(f"[TOPO-DEBUG] {stage} Residue name={target_res.name} id={target_res.id}")
        for atom in target_res.atoms():
            neighbors = bond_map.get(atom.index, [])
            if len(neighbors) == 0:
                neighbor_str = '(none)'
            else:
                parts = []
                for nb in neighbors:
                    nb_res = nb.residue
                    parts.append(f"{nb.index}({nb_res.name}:{nb_res.chain.id}:{nb_res.id}:{nb.name})")
                neighbor_str = ', '.join(parts)
            print(f"[TOPO-DEBUG] {stage} atom index={atom.index:>5} name={atom.name:<4} neighbors_in_topology: {neighbor_str}")
        print()


    def _debug_print_topology_summary(self, pdb_str, stage=''):
        pdb = openmm_app.PDBFile(io.StringIO(pdb_str))
        self._debug_print_topology_residue_bonds(
            pdb.topology,
            TARGET_CHAIN_ID,
            0,
            stage=stage,
            label=f'First residue in chain {TARGET_CHAIN_ID}',
        )
        target_chain_residues = None
        for chain in pdb.topology.chains():
            if chain.id == TARGET_CHAIN_ID:
                target_chain_residues = list(chain.residues())
                break
        if target_chain_residues is not None and len(target_chain_residues) >= 2:
            self._debug_print_topology_residue_bonds(
                pdb.topology,
                TARGET_CHAIN_ID,
                len(target_chain_residues) - 2,
                stage=stage,
                label=f'Penultimate residue in chain {TARGET_CHAIN_ID}',
            )


    def _remove_target_chain_first_ACE_H3(self, pdb_str):
        residues = self._get_target_chain_residues_in_order(pdb_str)
        if len(residues) == 0:
            return pdb_str
        first_res = residues[0]
        if first_res['res_name'] != 'ACE':
            return pdb_str

        atom_records = self._parse_atom_records(pdb_str)
        target_serial = self._find_atom_serial(
            atom_records,
            chain_id=TARGET_CHAIN_ID,
            residue_key=first_res['residue_key'],
            res_name='ACE',
            atom_name='H3',
        )
        if target_serial is None:
            return pdb_str
        return self._remove_atom_and_related_conect(pdb_str, target_serial)


    def _remove_target_chain_penultimate_CYS_HG(self, pdb_str):
        residues = self._get_target_chain_residues_in_order(pdb_str)
        if len(residues) < 2:
            return pdb_str
        penultimate_res = residues[-2]
        if penultimate_res['res_name'] != 'CYS':
            return pdb_str

        atom_records = self._parse_atom_records(pdb_str)
        target_serial = self._find_atom_serial(
            atom_records,
            chain_id=TARGET_CHAIN_ID,
            residue_key=penultimate_res['residue_key'],
            res_name='CYS',
            atom_name='HG',
        )
        if target_serial is None:
            return pdb_str
        return self._remove_atom_and_related_conect(pdb_str, target_serial)

    def _sanitize_standard_residues(self, pdb_str):
        """
        Keep only ATOM/HETATM/TER/END records and drop all legacy CONECT.
        Standard residue bonds will be inferred by OpenMM from chemistry templates.
        We will add back only the custom thioether CONECT needed for chain B later.
        """
        kept_lines = []
        for line in pdb_str.splitlines():
            rec = line[:6].strip()
            if rec in ('ATOM', 'HETATM', 'TER', 'END', 'ENDMDL', 'MODEL', 'TITLE', 'REMARK'):
                kept_lines.append(line)
        return '\n'.join(kept_lines) + '\n'


    def _rebuild_target_chain_ace_thioether_conect(self, pdb_str):
        pdb_str = self._remove_terminal_end(pdb_str)
        atom_records = self._parse_atom_records(pdb_str)
        residues = self._get_target_chain_residues_in_order(pdb_str)
        if len(residues) < 2:
            return self._append_final_end(pdb_str)

        first_res = residues[0]
        penultimate_res = residues[-2]
        if first_res['res_name'] != 'ACE' or penultimate_res['res_name'] != 'CYS':
            return self._append_final_end(pdb_str)

        ace_C = self._find_atom_serial(atom_records, TARGET_CHAIN_ID, first_res['residue_key'], 'ACE', 'C')
        ace_O = self._find_atom_serial(atom_records, TARGET_CHAIN_ID, first_res['residue_key'], 'ACE', 'O')
        ace_CH3 = self._find_atom_serial(atom_records, TARGET_CHAIN_ID, first_res['residue_key'], 'ACE', 'CH3')
        ace_H1 = self._find_atom_serial(atom_records, TARGET_CHAIN_ID, first_res['residue_key'], 'ACE', 'H1')
        ace_H2 = self._find_atom_serial(atom_records, TARGET_CHAIN_ID, first_res['residue_key'], 'ACE', 'H2')

        next_N = None
        if len(residues) >= 2:
            second_res = residues[1]
            next_N = self._find_atom_serial(
                atom_records,
                TARGET_CHAIN_ID,
                second_res['residue_key'],
                second_res['res_name'],
                'N',
            )

        cys_SG = self._find_atom_serial(atom_records, TARGET_CHAIN_ID, penultimate_res['residue_key'], 'CYS', 'SG')

        required = [ace_C, ace_O, ace_CH3, ace_H1, ace_H2, next_N, cys_SG]
        if any(x is None for x in required):
            return self._append_final_end(pdb_str)

        conect_lines = []
        conect_lines.append(f'CONECT {ace_C} {ace_O} {ace_CH3} {next_N}')
        conect_lines.append(f'CONECT {ace_O} {ace_C}')
        conect_lines.append(f'CONECT {ace_CH3} {ace_C} {ace_H1} {ace_H2} {cys_SG}')
        conect_lines.append(f'CONECT {ace_H1} {ace_CH3}')
        conect_lines.append(f'CONECT {ace_H2} {ace_CH3}')
        conect_lines.append(f'CONECT {next_N} {ace_C}')
        conect_lines.append(f'CONECT {cys_SG} {ace_CH3}')

        pdb_str = pdb_str + '\n'.join(conect_lines) + '\n'
        pdb_str = self._append_final_end(pdb_str)
        return pdb_str

    def _is_standard_peptide_residue(self, res):
        names = {
            'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
            'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
            'ACE', 'NME'
        }
        return res.name in names

    def _find_atom_in_residue(self, res, atom_name):
        for atom in res.atoms():
            if atom.name == atom_name:
                return atom
        return None

    def _is_adjacent_peptide_bond(self, atom1, atom2, chain_residues):
        r1 = atom1.residue
        r2 = atom2.residue
        if r1.chain.id != r2.chain.id:
            return False
        if r1 == r2:
            return False

        try:
            i1 = chain_residues.index(r1)
            i2 = chain_residues.index(r2)
        except ValueError:
            return False

        if abs(i1 - i2) != 1:
            return False

        if atom1.name == 'C' and atom2.name == 'N':
            return i2 == i1 + 1
        if atom2.name == 'C' and atom1.name == 'N':
            return i1 == i2 + 1
        return False

    def _is_disulfide_bond(self, atom1, atom2):
        return atom1.name == 'SG' and atom2.name == 'SG' and atom1.residue != atom2.residue


    def _is_target_chain_thioether_bond(self, atom1, atom2, ace_res, cys_res):
        cond1 = atom1.residue == ace_res and atom1.name == 'CH3' and atom2.residue == cys_res and atom2.name == 'SG'
        cond2 = atom2.residue == ace_res and atom2.name == 'CH3' and atom1.residue == cys_res and atom1.name == 'SG'
        return cond1 or cond2

    def _should_keep_bond(self, atom1, atom2, chain_to_residues, ace_res, cys_res):
        if atom1.residue == atom2.residue:
            return True

        if ace_res is not None and cys_res is not None and self._is_target_chain_thioether_bond(atom1, atom2, ace_res, cys_res):
            return True

        if self._is_disulfide_bond(atom1, atom2):
            # The special penultimate CYS in chain B is reserved for the
            # ACE:CH3--SG thioether only. Any extra SG-SG bond involving this
            # residue must be discarded, otherwise the custom CYSC template
            # will see an over-connected sulfur.
            if cys_res is not None:
                if (atom1.residue == cys_res and atom1.name == 'SG') or (atom2.residue == cys_res and atom2.name == 'SG'):
                    if self.debug:
                        print(
                            '[TOPO-CLEAN] drop disulfide on special chain B CYS:',
                            f'{atom1.residue.name}:{atom1.residue.chain.id}:{atom1.residue.id}:{atom1.name}',
                            '--',
                            f'{atom2.residue.name}:{atom2.residue.chain.id}:{atom2.residue.id}:{atom2.name}'
                        )
                    return False
            return True

        residues = chain_to_residues.get(atom1.residue.chain.id, [])
        if atom2.residue.chain.id == atom1.residue.chain.id and self._is_adjacent_peptide_bond(atom1, atom2, residues):
            return True

        return False


    def _rebuild_clean_topology_from_pdb(self, pdb):
        old_top = pdb.topology
        positions = pdb.positions

        chain_to_residues = {}
        for chain in old_top.chains():
            chain_to_residues[chain.id] = list(chain.residues())

        ace_res = None
        cys_res = None
        target_chain_residues = chain_to_residues.get(TARGET_CHAIN_ID, [])
        if len(target_chain_residues) >= 2 and target_chain_residues[0].name == 'ACE' and target_chain_residues[-2].name == 'CYS':
            ace_res = target_chain_residues[0]
            cys_res = target_chain_residues[-2]

        new_top = openmm_app.Topology()
        new_top.setPeriodicBoxVectors(old_top.getPeriodicBoxVectors())

        atom_map = {}
        res_map = {}
        chain_map = {}

        for old_chain in old_top.chains():
            new_chain = new_top.addChain(old_chain.id)
            chain_map[old_chain] = new_chain
            for old_res in old_chain.residues():
                new_res = new_top.addResidue(old_res.name, new_chain, old_res.id, old_res.insertionCode)
                res_map[old_res] = new_res
                for old_atom in old_res.atoms():
                    formal_charge = getattr(old_atom, 'formalCharge', None)
                    new_atom = new_top.addAtom(old_atom.name, old_atom.element, new_res, old_atom.id)
                    atom_map[old_atom] = new_atom

        kept = 0
        dropped = 0
        for a1, a2 in old_top.bonds():
            if self._should_keep_bond(a1, a2, chain_to_residues, ace_res, cys_res):
                new_top.addBond(atom_map[a1], atom_map[a2])
                kept += 1
            else:
                dropped += 1
                if self.debug:
                    print(
                        '[TOPO-CLEAN] drop bond:',
                        f'{a1.residue.name}:{a1.residue.chain.id}:{a1.residue.id}:{a1.name}',
                        '--',
                        f'{a2.residue.name}:{a2.residue.chain.id}:{a2.residue.id}:{a2.name}'
                    )

        ace_ch3_old = self._find_atom_in_residue(ace_res, 'CH3') if ace_res is not None else None
        cys_sg_old = self._find_atom_in_residue(cys_res, 'SG') if cys_res is not None else None

        ace_ch3_new = atom_map.get(ace_ch3_old) if ace_ch3_old is not None else None
        cys_sg_new = atom_map.get(cys_sg_old) if cys_sg_old is not None else None
        if ace_ch3_new is not None and cys_sg_new is not None:
            existing = set()
            for x, y in new_top.bonds():
                existing.add((x, y))
                existing.add((y, x))
            if (ace_ch3_new, cys_sg_new) not in existing:
                new_top.addBond(ace_ch3_new, cys_sg_new)
                if self.debug:
                    print(f'[TOPO-CLEAN] Added chain {TARGET_CHAIN_ID} thioether bond: ACE:CH3 -- CYS:SG')

        if self.debug:
            print(f'[TOPO-CLEAN] kept={kept} dropped={dropped}')

        return new_top, positions

    def _minimize(self, pdb_str):
        pdb = openmm_app.PDBFile(io.StringIO(pdb_str))
        clean_topology, clean_positions = self._rebuild_clean_topology_from_pdb(pdb)

        if self.debug:
            clean_pdb_str = self._get_pdb_string(clean_topology, clean_positions)
            self._debug_print_topology_summary(clean_pdb_str, stage='[after_topology_clean]')

        force_field = openmm_app.ForceField(charmm36_xml, custom_xml)
        system = force_field.createSystem(clean_topology, constraints=None)

        force = openmm.CustomExternalForce('0.5 * k * ((x-x0)^2 + (y-y0)^2 + (z-z0)^2)')
        force.addGlobalParameter('k', self.stiffness)
        for p in ['x0', 'y0', 'z0']:
            force.addPerParticleParameter(p)

        for chain in clean_topology.chains():
            for atom in chain.atoms():
                if atom.element is not None and atom.element.name != 'hydrogen':
                    force.addParticle(atom.index, clean_positions[atom.index])

        system.addForce(force)
        integrator = openmm.LangevinIntegrator(0, 0.01, 0.0)
        platform = openmm.Platform.getPlatformByName(self.platform)
        if self.platform == 'CPU':
            platform.setPropertyDefaultValue('Threads', '1')
        simulation = openmm_app.Simulation(clean_topology, system, integrator, platform)
        simulation.context.setPositions(clean_positions)

        ret = {}
        state = simulation.context.getState(getEnergy=True, getPositions=True)
        ret['einit'] = state.getPotentialEnergy().value_in_unit(ENERGY)
        ret['posinit'] = state.getPositions(asNumpy=True).value_in_unit(LENGTH)

        simulation.minimizeEnergy(maxIterations=self.max_iterations, tolerance=self.tolerance)

        state = simulation.context.getState(getEnergy=True, getPositions=True)
        ret['efinal'] = state.getPotentialEnergy().value_in_unit(ENERGY)
        ret['pos'] = state.getPositions(asNumpy=True).value_in_unit(LENGTH)
        ret['min_pdb'] = self._get_pdb_string(simulation.topology, state.getPositions())

        return ret['min_pdb'], ret

    def _add_energy_remarks(self, pdb_str, ret):
        pdb_lines = pdb_str.splitlines()
        pdb_lines.insert(1, 'REMARK   1  FINAL ENERGY:   {:.3f} KCAL/MOL'.format(ret['efinal']))
        pdb_lines.insert(1, 'REMARK   1  INITIAL ENERGY: {:.3f} KCAL/MOL'.format(ret['einit']))
        return '\n'.join(pdb_lines)


    def __call__(self, pdb_str, out_path, return_info=True):
        if '\n' not in pdb_str and pdb_str.lower().endswith('.pdb'):
            with open(pdb_str) as f:
                pdb_str = f.read()

        pdb_fixed = self._fix(pdb_str)
        if self.debug:
            self._debug_print_target_chain_first_ACE_bonds(pdb_fixed, stage='[after_fix]')
            self._debug_print_target_chain_penultimate_CYS_bonds(pdb_fixed, stage='[after_fix]')

        pdb_fixed = self._remove_target_chain_first_ACE_H3(pdb_fixed)
        pdb_fixed = self._remove_target_chain_penultimate_CYS_HG(pdb_fixed)
        if self.debug:
            self._debug_print_target_chain_first_ACE_bonds(pdb_fixed, stage='[after_remove_H]')
            self._debug_print_target_chain_penultimate_CYS_bonds(pdb_fixed, stage='[after_remove_H]')

        pdb_fixed = self._sanitize_standard_residues(pdb_fixed)

        pdb_fixed = self._rebuild_target_chain_ace_thioether_conect(pdb_fixed)
        if self.debug:
            self._debug_print_target_chain_first_ACE_bonds(pdb_fixed, stage='[after_rebuild_conect]')
            self._debug_print_target_chain_penultimate_CYS_bonds(pdb_fixed, stage='[after_rebuild_conect]')
            self._debug_print_topology_summary(pdb_fixed, stage='[before_minimize_topology]')

        pdb_min, ret = self._minimize(pdb_fixed)
        pdb_min = self._add_energy_remarks(pdb_min, ret)

        with open(out_path, 'w') as f:
            f.write(pdb_min)

        if return_info:
            return pdb_min, ret
        else:
            return pdb_min


def _chunk_list(items, n_chunks):
    if n_chunks <= 1:
        return [items]
    n_chunks = min(n_chunks, max(1, len(items)))
    chunks = [[] for _ in range(n_chunks)]
    for i, item in enumerate(items):
        chunks[i % n_chunks].append(item)
    return [c for c in chunks if c]


def _mp_worker_minimize(pairs, platform, q, debug=False):
    try:
        minimizer = ForceFieldMinimizer(platform=platform, debug=debug)
    except Exception as e:
        for inp, _ in pairs:
            q.put(('fail', inp, f'Failed to initialize minimizer: {e}'))
        q.put(('done',))
        return

    for input_file_path, output_file_path in pairs:
        try:
            minimizer(input_file_path, output_file_path, return_info=False)
            q.put(('ok', input_file_path, ''))
        except Exception as e:
            q.put(('fail', input_file_path, str(e)))
    q.put(('done',))


def process_directory(input_dir, output_dir, platform='CUDA', processes=1, debug=False):
    if not os.path.exists(input_dir):
        print(f"{input_dir} doesn't exist")
        return

    os.makedirs(output_dir, exist_ok=True)

    pdb_files = []
    for root, dirs, files in os.walk(input_dir):
        relative_path = os.path.relpath(root, input_dir)
        if relative_path == '.':
            relative_path = ''

        output_subdir = os.path.join(output_dir, relative_path)
        os.makedirs(output_subdir, exist_ok=True)

        for file in files:
            if file.lower().endswith('.pdb'):
                input_file_path = os.path.join(root, file)
                base_name, ext = os.path.splitext(file)
                output_file_name = f'{base_name}_relaxed{ext}'
                output_file_path = os.path.join(output_subdir, output_file_name)
                pdb_files.append((input_file_path, output_file_path))

    if len(pdb_files) == 0:
        print('No PDB files found under input directory.')
        return

    if processes is None or processes <= 1 or len(pdb_files) <= 1:
        minimizer = ForceFieldMinimizer(platform=platform, debug=debug)
        processed_files = 0
        failed_files = 0
        for input_file_path, output_file_path in tqdm(pdb_files, desc='Processing files'):
            try:
                minimizer(input_file_path, output_file_path, return_info=False)
                processed_files += 1
            except Exception as e:
                print(f'Failed to process {input_file_path}: {e}')
                failed_files += 1
        if failed_files > 0:
            print(f'[DONE] ok={processed_files} fail={failed_files} total={len(pdb_files)}')
        return

    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    chunks = _chunk_list(pdb_files, int(processes))
    procs = []
    for chunk in chunks:
        p = ctx.Process(target=_mp_worker_minimize, args=(chunk, platform, q, debug))
        p.daemon = False
        p.start()
        procs.append(p)

    processed_files = 0
    failed_files = 0
    done_workers = 0
    with tqdm(total=len(pdb_files), desc='Processing files') as pbar:
        while done_workers < len(procs):
            msg = q.get()
            if not msg:
                continue
            tag = msg[0]
            if tag == 'done':
                done_workers += 1
                continue
            if tag == 'ok':
                processed_files += 1
                pbar.update(1)
            elif tag == 'fail':
                failed_files += 1
                pbar.update(1)
                input_file_path = msg[1]
                err = msg[2] if len(msg) > 2 else ''
                print(f'Failed to process {input_file_path}: {err}')

    for p in procs:
        p.join()

    if failed_files > 0:
        print(f'[DONE] ok={processed_files} fail={failed_files} total={len(pdb_files)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Minimize PDB files using OpenMM')
    parser.add_argument('input', help='Input file or directory path')
    parser.add_argument('output', help='Output file or directory path')
    parser.add_argument('--platform', choices=['CPU', 'CUDA'], default='CUDA',
                        help='Computation platform (default: CUDA)')
    parser.add_argument('-p', '--processes', type=int, default=1,
                        help='Number of processes for directory mode (default: 1)')
    parser.add_argument('--debug', action='store_true',
                        help='Print 3-stage CONECT-based bonded information for the first ACE and penultimate CYS in chain B')
    args = parser.parse_args()

    if os.path.isfile(args.input):
        if not args.input.lower().endswith('.pdb'):
            print(f"Error: Input file '{args.input}' is not a PDB file")
            exit(1)

        output_dir = os.path.dirname(args.output)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        if not args.output.lower().endswith('_relaxed.pdb'):
            base_name, ext = os.path.splitext(args.output)
            args.output = f'{base_name}_relaxed{ext}'

        minimizer = ForceFieldMinimizer(platform=args.platform, debug=args.debug)
        minimizer(args.input, args.output, return_info=False)
    else:
        process_directory(args.input, args.output, platform=args.platform, processes=args.processes, debug=args.debug)

