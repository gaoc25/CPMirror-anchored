#!/usr/bin/python
# -*- coding:utf-8 -*-
import random
import numpy as np
from typing import Optional
import torch
from utils import register as R

from .resample import ClusterResampler, ValidationClusterResampler
from .base import BaseDataset, Summary


@R.register('PeptideDataset')
class PeptideDataset(BaseDataset):

    def __init__(
            self,
            mmap_dir: str,
            specify_data: Optional[str] = None,
            specify_index: Optional[str] = None,
            cluster: Optional[str] = None,
            length_type: str = 'atom',
            receptor_cutoff: tuple = (10.0, 20.0), # receptor cutoff distance
            is_valid: bool = False, 
            valid_n_sample: int = 1000 
        ) -> None:
        super().__init__(mmap_dir, specify_data, specify_index)
        self.mmap_dir = mmap_dir
        
        if cluster is not None:
            if is_valid:
                self.resampler = ValidationClusterResampler(cluster, n_sample=valid_n_sample)
            else:
                self.resampler = ClusterResampler(cluster)
        else:
            self.resampler = None
            
        self.length_type = length_type
        self.min_dist_range = receptor_cutoff
        self.is_valid = is_valid
        self.valid_n_sample = valid_n_sample

        self.dynamic_idxs = None
        self.update_epoch()

    def _map_idx(self, idx: int) -> int:
        return int(idx) if self.dynamic_idxs is None else int(self.dynamic_idxs[idx])

    def update_epoch(self):
        if self.resampler is not None:
            if self.is_valid:
                idxs = self.resampler()
                self.dynamic_idxs = np.asarray(idxs, dtype=np.int32) 
                sampled_ids = [self.id_at(int(i)) for i in self.dynamic_idxs]
                print(f"valid sample: \n {sampled_ids}") # Get valid sample id for monitoring
            else:
                idxs = self.resampler(len(self))
                self.dynamic_idxs = np.asarray(idxs, dtype=np.int32) # here we get the dynamic idxs
        else:
            self.dynamic_idxs = None

    ########## Start of Overloading ##########
    def get_id(self, idx):
        return self.id_at(self._map_idx(idx))  

    def get_len(self, idx):
        idx = self._map_idx(idx) # This should be maintained, maybe. Unlike get_summary() below
        # Left here since we don't use this info and function here
        props = self._properties[idx]

        lig_atom_count = props['lig_num_atoms']
        lig_block_count = props['lig_num_blocks']

        if self.length_type == 'atom':
            rec_atom_count = 0
            rec_counts = props['rec_block_atom_counts']
            lo, hi = self.min_dist_range
            th = random.uniform(lo, hi)
            import numpy as np
            mask = np.asarray(props['rec_block_min_dists'], dtype=np.float32) <= th
            for i in np.flatnonzero(mask):
                rec_atom_count += rec_counts[i]
            return rec_atom_count + lig_atom_count
        
        elif self.length_type == 'block':
            lo, hi = self.min_dist_range
            th = random.uniform(lo, hi)
            import numpy as np
            rec_block_count = int((np.asarray(props['rec_block_min_dists'], dtype=np.float32) <= th).sum())
            return rec_block_count + lig_block_count
        
        else:
            raise NotImplementedError(f'length type {self.length_type} not recognized')

    def get_summary(self, idx: int):
        '''
        A little bit tricky here...
        for idx and resampler, the pathway is as below:
            we start at __getitem__() in peptide.py where we firstly call _map_idx(idx)
            then, the resampled index is send to super().__getitem__()
            where two operations are performed:
                1. get_raw_data()
                2. get_summary()
            in get_raw_data(), the idx is send to mmap_dataset.py directly
            yet in get_summary(), it is inplemented by peptide.py, which is here
            so that here we should NOT resample the idx again!
        There might be a more elegant way...
        -- 0929
        '''
        _id = self.id_at(idx) 
        props = self._properties[idx]
        cplx  = self.get_raw_data(idx)

        def _normalize_pair(pair):
            chain, bid = pair
            chain = str(chain)
            resseq, icode = bid 
            resseq = int(resseq)
            icode = "" if icode is None else str(icode)
            return (chain, (resseq, icode))

        rec_block_ids_all = [_normalize_pair(p) for p in props['rec_block_ids']]

        rec_min_dists = np.asarray(props['rec_block_min_dists'], dtype=np.float32)
        pep_chain = props['ligand_chain_ids'][0]

        lo, hi = self.min_dist_range
        th = random.uniform(lo, hi)
        valid_mask = rec_min_dists <= th

        valid_pocket_block_ids = [rec_block_ids_all[i] for i in np.flatnonzero(valid_mask)]

        pep_chain_blocks = cplx[pep_chain]
        pep_block_ids = [(pep_chain, block.id) for block in pep_chain_blocks]

        generate_mask = [0 for _ in valid_pocket_block_ids] + [1 for _ in pep_block_ids]
        center_mask   = [1 for _ in valid_pocket_block_ids] + [0 for _ in pep_block_ids]
        if len(valid_pocket_block_ids) == 0:  
            center_mask = [1 for _ in pep_block_ids]

        summary = Summary(
            id=_id,
            ref_pdb=_id + '_ref.pdb',
            ref_seq=props['ligand_sequences'][0], # here the f255 is considered as 4 blocks...
            target_chain_ids=props['target_chain_ids'],
            ligand_chain_ids=props['ligand_chain_ids'],
            select_indexes=valid_pocket_block_ids + pep_block_ids,
            generate_mask=generate_mask,
            center_mask=center_mask
        )
        return summary

    ########## End of Overloading ##########

    def __getitem__(self, idx: int):
        idx = self._map_idx(idx)
        props = self._properties[idx]  # 获取properties
        data = super().__getitem__(idx)
        
        ligand_sequence = props['ligand_sequences'][0] if props['ligand_sequences'] else ''
        
        if ligand_sequence.startswith('f2551') and ligand_sequence.endswith('2f275'):
            cyclic_type = 3  # isopep
        elif ligand_sequence.startswith('f255') and ligand_sequence.endswith('3f275'):
            filename = self.id_at(idx)
            if '_thioether' in filename:
                cyclic_type = 4  # thioether
            else:
                cyclic_type = 2  # disulf
        else:
            cyclic_type = 1  # headtail

        n_blocks = len(data['block_lengths'])
        generate_mask = data['generate_mask']
        cyclic_type_tensor = torch.zeros(n_blocks, dtype=torch.long) # 0: context
        cyclic_type_tensor[generate_mask] = cyclic_type
        
        data['cyclic_type'] = cyclic_type_tensor
        
        # peptide position ids start from 1
        gen_mask = data['generate_mask']
        pep_position_ids = data['position_ids'][gen_mask]
        pep_position_ids = pep_position_ids - pep_position_ids.min() + 1
        data['position_ids'][gen_mask] = pep_position_ids
        return data
