#!/usr/bin/python
# -*- coding:utf-8 -*-
from copy import deepcopy
from numbers import Number
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from data.bioparse import Complex


def should_mirror_chirality(config: dict) -> bool:
    chirality = config.get('chirality', 'L')
    return str(chirality).strip().upper() == 'D'


def should_output_sdf(config: dict) -> bool:
    value = config.get('output_sdf', False)
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'y'}
    return bool(value)


def mirror_coordinates(coordinates: Any):
    if (
        isinstance(coordinates, (list, tuple))
        and len(coordinates) == 3
        and all(isinstance(coord, Number) for coord in coordinates)
    ):
        return [-float(coord) for coord in coordinates]
    return [mirror_coordinates(item) for item in coordinates]


def mirror_complex_coordinates(cplx: 'Complex', inplace: bool = False) -> 'Complex':
    if not inplace:
        cplx = deepcopy(cplx)
    for molecule in cplx:
        for block in molecule:
            for atom in block:
                atom.coordinate = [-float(coord) for coord in atom.coordinate]
    return cplx
