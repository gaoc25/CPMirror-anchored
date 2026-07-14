#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
Anchored peptide generation script.

Extends the standard api.generate pipeline with the ability to fix one or more
peptide residues at specified 3D positions during LDM inference.  This is useful
for designing inhibitory peptides that target a specific location on an enzyme
surface (e.g. near the catalytic cysteine).

Two modes are supported (configured via sample_opt.anchor.mode):

  hard  — The anchor residue's latent coordinate Zx follows the exact DDPM
          forward trajectory in reverse, i.e. Zx(t) = sqrt(ᾱ_t)·clean + √(1-ᾱ_t)·noise.
          A single noise vector is sampled and shared across all samples in the
          batch so every generated peptide anchors at the same spatial position.
          This is the recommended mode for pharmacophore-anchored design.

  soft  — The anchor is pulled toward its target via energy-based gradient
          guidance at each denoising step.  Allows more flexibility / diversity
          at the cost of less precise anchor placement.

Usage (identical to api.generate but with anchor in sample_opt):

  python -m api.generate_anchored \\
    --config api/demo/anchored_config.yaml \\
    --ckpt checkpoints/model.ckpt \\
    --save_dir ./outputs/anchored \\
    --gpu 0
"""

import os
import argparse
import copy
import yaml

from utils.config_utils import overwrite_values
from utils.chirality import should_mirror_chirality, should_output_sdf
from utils.logger import print_log
from utils.random_seed import setup_seed

# Reuse the core pipeline from generate.py
from .generate import (
    generate_for_one_template,
    PDBDataset,
)
import utils.register as R


def parse():
    parser = argparse.ArgumentParser(
        description='Generate anchored peptides with fixed residue positions'
    )
    parser.add_argument('--config', type=str, required=True,
                        help='Path to the test configuration (YAML)')
    parser.add_argument('--ckpt', type=str, default='./checkpoints/model.ckpt',
                        help='Path to checkpoint')
    parser.add_argument('--save_dir', type=str, required=True,
                        help='Directory to save generated peptides')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU to use, -1 for cpu')
    parser.add_argument('--n_cpus', type=int, default=4,
                        help='Number of CPU workers for parallel saving')
    return parser.parse_known_args()


def _mirror_anchor_targets(anchor_config):
    """Negate all target_xyz coordinates for chirality=D mirroring."""
    if anchor_config is None:
        return anchor_config
    cfg = copy.deepcopy(anchor_config)
    for entry in cfg.get('residues', []):
        if 'target_xyz' in entry:
            entry['target_xyz'] = [-x for x in entry['target_xyz']]
    return cfg


def main(args, opt_args):
    config = yaml.safe_load(open(args.config, 'r'))
    config = overwrite_values(config, opt_args)

    mirror_chirality = should_mirror_chirality(config)
    output_sdf = should_output_sdf(config)

    # --- Anchor-specific preprocessing ---
    sample_opt = config.get('sample_opt', {})
    anchor_config = sample_opt.get('anchor', None)

    if anchor_config is not None and mirror_chirality:
        print_log('chirality=D: mirroring anchor target coordinates', level='INFO')
        sample_opt['anchor'] = _mirror_anchor_targets(anchor_config)
        config['sample_opt'] = sample_opt
    # --- End anchor preprocessing ---

    if mirror_chirality:
        print_log(
            'chirality=D: mirroring input coordinates before generation '
            'and final outputs after generation',
            level='INFO'
        )

    # Load model
    import torch
    import time
    ckpt = args.ckpt
    print_log(f'Using checkpoint {ckpt}')
    start = time.time()
    model = torch.load(ckpt, map_location='cpu')
    print_log(f'Checkpoint loaded in {time.time() - start:.2f}s', level='INFO')
    device = torch.device('cpu' if args.gpu == -1 else f'cuda:{args.gpu}')
    start = time.time()
    model.to(device)
    model.eval()
    print_log(f'Model moved to {device} in {time.time() - start:.2f}s', level='INFO')

    # Load dataset and run generation
    batch_size = config.get('batch_size', 32)
    dataset_config = dict(config['dataset'])
    if 'pocket_threshold' in config and 'pocket_threshold' not in dataset_config:
        dataset_config['pocket_threshold'] = config['pocket_threshold']

    for template in config['templates']:
        print_log(f'Generating for template: {template}')
        out_dir = os.path.join(args.save_dir, template['class'], 'candidates')
        os.makedirs(out_dir, exist_ok=True)
        start = time.time()
        dataset = PDBDataset(
            **dataset_config,
            template_config=R.construct(template),
            mirror=mirror_chirality,
            n_workers=args.n_cpus
        )
        print_log(f'Dataset initialized in {time.time() - start:.2f}s', level='INFO')
        generate_for_one_template(
            model, dataset, config['n_samples'], batch_size,
            out_dir, device, config.get('sample_opt', {}),
            output_sdf, mirror_chirality, args.n_cpus
        )


if __name__ == '__main__':
    args, opt_args = parse()
    print_log(f'Overwriting args: {opt_args}')
    setup_seed(12)
    main(args, opt_args)
