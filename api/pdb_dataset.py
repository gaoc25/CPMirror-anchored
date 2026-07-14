#!/usr/bin/python
# -*- coding:utf-8 -*-
import os
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from typing import List

import torch

from data.bioparse.parser.pdb_to_complex import pdb_to_complex
from data.bioparse.interface import compute_pocket
from data.base import transform_data
from utils.chirality import mirror_complex_coordinates

from .templates import BaseTemplate, ComplexDesc


class PDBDataset(torch.utils.data.Dataset):
    def __init__(
            self,
            pdb_paths: List[str],
            tgt_chains: List[List[str]],
            lig_chains: List[List[str]],
            template_config: BaseTemplate,
            n_samples: int=1,
            mirror: bool=False,
            pocket_threshold: float=10.0,
            n_workers: int=1
        ):
        super().__init__()
        self.pdb_paths = pdb_paths
        self.tgt_chains = tgt_chains
        self.lig_chains = lig_chains
        self.mirror = mirror
        self.pocket_threshold = float(pocket_threshold)
        n_workers = max(1, int(n_workers))
        tasks = list(zip(pdb_paths, tgt_chains, lig_chains))
        if n_workers == 1 or len(tasks) <= 1:
            processed = [self._process_pdb(path, tgt, lig) for path, tgt, lig in tasks]
        else:
            with ThreadPoolExecutor(max_workers=min(n_workers, len(tasks))) as executor:
                processed = list(executor.map(lambda task: self._process_pdb(*task), tasks))
        self.cplxs = [cplx for cplx, _ in processed]
        self.pocket_block_ids = [pocket_block_ids for _, pocket_block_ids in processed]
        self.n_samples = n_samples
        self.config = template_config
        self._item_cache = {}

    def __getitem__(self, idx):
        idx = idx // self.n_samples
        sampled_size = None
        if self.config.size_min is not None and self.config.size_max is not None:
            sampled_size = int(self.config.sample_size(ComplexDesc(
                id=os.path.basename(os.path.splitext(self.pdb_paths[idx])[0]),
                cplx=self.cplxs[idx],
                tgt_chains=list(self.tgt_chains[idx]),
                lig_chains=list(self.lig_chains[idx]),
                pocket_block_ids=self.pocket_block_ids[idx],
            )))
        cache_key = (idx, sampled_size)
        if cache_key not in self._item_cache:
            self._item_cache[cache_key] = self._build_item(idx, sampled_size)
        return self._copy_cached_item(self._item_cache[cache_key])

    def _build_item(self, idx, sampled_size=None):
        cplx, pocket_block_ids = self.cplxs[idx], self.pocket_block_ids[idx]

        # edit the cplx with template (create new cplx of ligand and merge)
        cplx_desc = self.config(ComplexDesc(
            id=os.path.basename(os.path.splitext(self.pdb_paths[idx])[0]),
            cplx=cplx,
            tgt_chains=list(self.tgt_chains[idx]),
            lig_chains=list(self.lig_chains[idx]),
            pocket_block_ids=pocket_block_ids,
            sampled_size=sampled_size
        ))

        dummy_lig_block_ids = cplx_desc.lig_block_ids

        data = transform_data(cplx_desc.cplx, pocket_block_ids + dummy_lig_block_ids)
        data['generate_mask'] = torch.tensor(cplx_desc.generate_mask, dtype=torch.bool)
        data['center_mask'] = torch.tensor(cplx_desc.center_mask, dtype=torch.bool)
        if cplx_desc.topo_generate_mask is not None:
            data['topo_generate_mask'] = torch.tensor(cplx_desc.topo_generate_mask, dtype=torch.bool)

        data = self.config.set_control(data)
        data['cplx_desc'] = cplx_desc

        return data

    def _copy_cached_item(self, data):
        copied = {}
        for key, value in data.items():
            if key == 'cplx_desc':
                cplx_desc = copy(value)
                cplx_desc.tgt_chains = list(value.tgt_chains)
                cplx_desc.lig_chains = list(value.lig_chains)
                cplx_desc.pocket_block_ids = list(value.pocket_block_ids)
                cplx_desc.lig_block_ids = list(value.lig_block_ids)
                cplx_desc.center_mask = list(value.center_mask)
                cplx_desc.generate_mask = list(value.generate_mask)
                cplx_desc.topo_generate_mask = None if value.topo_generate_mask is None else list(value.topo_generate_mask)
                copied[key] = cplx_desc
            elif torch.is_tensor(value):
                copied[key] = value.clone()
            else:
                copied[key] = value
        return copied

    def __len__(self):
        return len(self.cplxs) * self.n_samples
    
    def _process_pdb(self, pdb_path, tgt_chains, lig_chains):
        
        cplx = pdb_to_complex(pdb_path, tgt_chains + lig_chains)
        if self.mirror:
            cplx = mirror_complex_coordinates(cplx, inplace=True)
        frag_lig_chains = []
        for mol in cplx:
            for c in lig_chains:
                if c + '_' in mol.id: frag_lig_chains.append(mol.id) # small molecules fragmented
        pocket_block_ids = compute_pocket(cplx, tgt_chains, list(lig_chains) + frag_lig_chains, dist_th=self.pocket_threshold)[0]
        return cplx, pocket_block_ids
    
    def collate_fn(self, batch):
        results = {}
        for key in batch[0]:
            values = [item[key] for item in batch]
            if key == 'lengths':
                results[key] = torch.tensor(values, dtype=torch.long)
            elif key == 'bonds': # need to add offsets
                offset = 0
                for i, bonds in enumerate(values):
                    bonds[:, :2] = bonds[:, :2] + offset # src/dst
                    offset += len(batch[i]['A'])
                results[key] = torch.cat(values, dim=0)
            elif key == 'cplx_desc':
                results[key] = values
            else:
                results[key] = torch.cat(values, dim=0)
        return results
    

if __name__ == '__main__':
    import sys
    dataset = PDBDataset([sys.argv[1]], sys.argv[2], sys.argv[3], BaseTemplate(10, 12)) # e.g. xxx.pdb AB CD
    print(dataset[0])
