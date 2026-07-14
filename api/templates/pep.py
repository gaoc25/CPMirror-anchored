#!/usr/bin/python
# -*- coding:utf-8 -*-
import utils.register as R
from data.bioparse.hierarchy import Atom, Block
import numpy as np
from .base import BaseTemplate


@R.register('LinearPeptide')
class LinearPeptide(BaseTemplate):
    def dummy_lig_block_bonds(self, cplx_desc, size):
        blocks = [Block(
            name='GLY', # use glycine instead of UNK so that is_aa can be identified as True
            atoms=[Atom(name='C', coordinate=[0, 0, 0], element='C', id=-1)],
            id=(i + 1, '')
        ) for i in range(size)]
        bonds = []
        return blocks, bonds

@R.register('CyclicPeptide')
class CyclicPeptide(BaseTemplate):
    def set_control(self, data):
        generate_size = sum(data['generate_mask'])
        if generate_size > 0:
            data['is_aa'][data['generate_mask']] = True
            if generate_size > 2:
                generate_indices = np.where(data['generate_mask'])[0]
                data['is_aa'][generate_indices[0]] = False 
                data['is_aa'][generate_indices[-1]] = False 
        return data

@R.register('HeadTailPeptide')
class HeadTailPeptide(BaseTemplate):
    def set_control(self, data):
        generate_size = sum(data['generate_mask'])
        if generate_size > 0:
            data['is_aa'][data['generate_mask']] = True
        return data