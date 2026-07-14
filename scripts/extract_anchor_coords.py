#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
Extract 3D coordinates of specific atoms from a PDB file for use as anchor targets.

Usage:
  python extract_anchor_coords.py 9FSK.pdb A 725 CYS SG
  python extract_anchor_coords.py 9FSK.pdb A 725 CYS CA --offset 2.5,0,0

Output is a YAML-ready anchor residue entry.
"""

import argparse
import sys


def parse_pdb_atom_line(line):
    """Parse an ATOM/HETATM line from a PDB file."""
    return {
        'serial': int(line[6:11].strip()),
        'name': line[12:16].strip(),
        'resName': line[17:20].strip(),
        'chainID': line[21:22].strip(),
        'resSeq': int(line[22:26].strip()),
        'x': float(line[30:38].strip()),
        'y': float(line[38:46].strip()),
        'z': float(line[46:54].strip()),
    }


def find_atom(pdb_path, chain, resseq, resname, atomname):
    """Find the first matching atom in a PDB file."""
    matches = []
    with open(pdb_path, 'r') as f:
        for line in f:
            if not line.startswith(('ATOM  ', 'HETATM')):
                continue
            a = parse_pdb_atom_line(line)
            if (a['chainID'] == chain and
                a['resSeq'] == resseq and
                a['resName'].upper() == resname.upper() and
                a['name'].upper() == atomname.upper()):
                matches.append(a)
    return matches


def main():
    parser = argparse.ArgumentParser(
        description='Extract atom coordinates from PDB for anchor target definition'
    )
    parser.add_argument('pdb', help='Path to PDB file')
    parser.add_argument('chain', help='Chain ID (e.g. A)')
    parser.add_argument('resseq', type=int, help='Residue sequence number')
    parser.add_argument('resname', help='Residue name (e.g. CYS)')
    parser.add_argument('atomname', help='Atom name (e.g. SG, CA, NE2)')
    parser.add_argument('--offset', type=str, default='0,0,0',
                        help='Offset vector from atom, comma-separated (e.g. 2.5,0,0)')
    parser.add_argument('--block-idx', type=int, default=0,
                        help='Block index of the anchor in the generated peptide')
    parser.add_argument('--fix-aa', type=str, default=None,
                        help='Fix anchor residue to this amino acid (3-letter code)')
    args = parser.parse_args()

    offset = [float(x) for x in args.offset.split(',')]
    if len(offset) != 3:
        print('Error: --offset must be three comma-separated floats', file=sys.stderr)
        sys.exit(1)

    matches = find_atom(args.pdb, args.chain, args.resseq, args.resname, args.atomname)

    if not matches:
        print(f'No atom found: chain={args.chain}, resseq={args.resseq}, '
              f'resname={args.resname}, atom={args.atomname}', file=sys.stderr)
        sys.exit(1)

    atom = matches[0]
    target = [atom['x'] + offset[0], atom['y'] + offset[1], atom['z'] + offset[2]]

    print(f'# Atom: {atom["resName"]}{atom["resSeq"]} {atom["name"]} '
          f'(chain {atom["chainID"]}) at [{atom["x"]:.3f}, {atom["y"]:.3f}, {atom["z"]:.3f}]')
    if any(o != 0 for o in offset):
        print(f'# Offset applied: {offset}')
    print(f'# Target position: [{target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}]')
    print()
    print('  - block_idx: {}'.format(args.block_idx))
    print('    target_xyz: [{:.3f}, {:.3f}, {:.3f}]'.format(*target))
    if args.fix_aa:
        print('    fix_aa: {}'.format(args.fix_aa.upper()))
    else:
        print('    # fix_aa: CYS  # uncomment to force amino acid type')


if __name__ == '__main__':
    main()
