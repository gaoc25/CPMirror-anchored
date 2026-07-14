#!/usr/bin/python
# -*- coding:utf-8 -*-
'''
0925 modify
(1) multiprocessing
(2) save min dist of each receptor residue to cyclic peptide
'''
import os
import argparse
import gzip

from data.mmap_dataset import create_mmap
from data.bioparse.parser.pdb_to_complex import pdb_to_complex
from data.bioparse.interface import compute_pocket
from data.bioparse.vocab import VOCAB
from data.bioparse.utils import recur_index
from data.bioparse.fragment import brics_complex
from utils.logger import print_log


def parse():
    parser = argparse.ArgumentParser(description='Process protein-peptide complexes')
    parser.add_argument('--index', type=str, default=None, help='Index file of the dataset')
    parser.add_argument('--out_dir', type=str, required=True, help='Output Directory')
    parser.add_argument('--pocket_th', type=float, default=20.0,
                        help='Threshold for determining binding site, should not be changed because we will sample 10-20A during dataset getitem')
    parser.add_argument('--root_dir', type=str, required=True, help='the parent dir of pdbs dir')
    parser.add_argument('--remove_het', action='store_true', help='Remove HETATM (for test set)')
    return parser.parse_args()

def process_iterator(items, pocket_th, remove_het=False):

    for cnt, pdb_id in enumerate(items):
        summary = items[pdb_id]
        rec_chain, lig_chain = summary['rec_chain'], summary['pep_chain']
        cplx = pdb_to_complex(summary['pdb_path'], selected_chains=[rec_chain, lig_chain], remove_het=remove_het)

        target_blocks = cplx[rec_chain].blocks
        lig_blocks = cplx[lig_chain].blocks
        target_seq = ''.join([VOCAB.abrv_to_symbol(block.name) for block in target_blocks])
        lig_seq = ''.join([VOCAB.abrv_to_symbol(block.name) for block in lig_blocks])
        
        rec_block_ids, _, min_distances = compute_pocket(cplx, [rec_chain], [lig_chain], dist_th=pocket_th)
        
        rec_block_min_dists = [float(min_dist) for min_dist in min_distances]
        rec_block_atom_counts = [len(block.atoms) for block in target_blocks]
        # Here we know that there are only one receptor chain, that is R. 
        # This is not a general code, only ok for current CPSea1.0 dataset.

        lig_block_ids = [(lig_chain,block.id) for block in lig_blocks]
        lig_num_blocks = len(lig_blocks)

        data = cplx.to_tuple()

        properties = {
            # rec is changable, so we don't save num_blocks or num_atoms
            'rec_block_ids': rec_block_ids,
            'rec_block_min_dists': rec_block_min_dists,
            'rec_block_atom_counts': rec_block_atom_counts,
            # lig is fixed, we can save num_blocks or num_atoms
            'lig_block_ids': lig_block_ids,
            'lig_num_atoms': sum([len(block) for block in lig_blocks]),
            'lig_num_blocks': lig_num_blocks,
            # some basic info
            'target_chain_ids': [rec_chain],
            'ligand_chain_ids': [lig_chain],
            'target_sequences': [target_seq],
            'ligand_sequences': [lig_seq],
        }
        
        yield pdb_id, data, properties, cnt


def main(args):

    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)

    # 1. get index file
    with open(args.index, 'r') as fin:
        lines = fin.readlines()
    indexes = {}
    root_dir = args.root_dir
    for line in lines:
        line = line.strip().split('\t')
        pdb_id = line[0]
        indexes[pdb_id] = {
            'rec_chain': line[1],
            'pep_chain': line[2],
            'pdb_path': os.path.join(root_dir, 'pdbs', pdb_id + '.pdb.gz') # For CPSea dataset, the files are .pdb.gz
        }

    # 2. process pdb files into our format (mmap)
    create_mmap(
        process_iterator(indexes, args.pocket_th, args.remove_het),
        args.out_dir, len(indexes))
    
    print_log('Finished!')


if __name__ == '__main__':
    main(parse())