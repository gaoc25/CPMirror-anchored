#!/usr/bin/python
# -*- coding:utf-8 -*-
import os
import shutil
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import yaml
import torch
from rdkit import Chem

from data.bioparse.writer.complex_to_pdb import complex_to_pdb
from utils.config_utils import overwrite_values
from utils.chirality import mirror_complex_coordinates, mirror_coordinates, should_mirror_chirality, should_output_sdf
from utils.logger import print_log
from utils.random_seed import setup_seed
import utils.register as R
from models.LDM.data_utils import OverwriteTask, _get_item, Recorder

from .pdb_dataset import PDBDataset, ComplexDesc
from .templates import BaseTemplate


def parse():
    parser = argparse.ArgumentParser(description='Generate peptides given epitopes')
    parser.add_argument('--config', type=str, required=True, help='Path to the test configuration')
    parser.add_argument('--ckpt', type=str, default='./checkpoints/model.ckpt', help='Path to checkpoint')
    parser.add_argument('--save_dir', type=str, required=True, help='Directory to save generated peptides')

    parser.add_argument('--gpu', type=int, default=0, help='GPU to use, -1 for cpu')
    parser.add_argument('--n_cpus', type=int, default=4, help='Number of CPU to use (for parallelly saving the generated results)')
    return parser.parse_known_args()


# utils
def to_device(data, device):
    if isinstance(data, dict):
        for key in data:
            data[key] = to_device(data[key], device)
    elif isinstance(data, list) or isinstance(data, tuple):
        res = [to_device(item, device) for item in data]
        data = type(data)(res)
    elif hasattr(data, 'to'):
        data = data.to(device)
    return data


def data_to_cplx(
        cplx_desc: ComplexDesc,
        template: BaseTemplate,
        S: list,
        X: list,
        A: list,
        ll: list,
        inter_bonds: tuple,
        intra_bonds: tuple,
        out_path: str,
        check_validity: bool=False,
        check_filters: bool=False,
        write_sdf: bool=False,
        mirror_output: bool=False
    ):
    '''
        Args:
            bonds: [row, col, prob, type], row and col are atom index, prob has confidence and distance
    '''

    task = OverwriteTask(
        cplx = cplx_desc.cplx,
        select_indexes = cplx_desc.pocket_block_ids + cplx_desc.lig_block_ids,
        generate_mask = cplx_desc.generate_mask,
        target_chain_ids = cplx_desc.tgt_chains,
        ligand_chain_ids = cplx_desc.lig_chains,
        S = S,
        X = X,
        A = A,
        ll = ll,
        inter_bonds = inter_bonds,
        intra_bonds = intra_bonds,
        out_path = out_path
    )

    def template_filter(cplx):
        cplx_desc.cplx = cplx
        return template.validate(cplx_desc)

    cplx, gen_mol, overwrite_indexes = task.get_overwritten_results(
        check_validity = check_validity,
        filters = [template_filter] if check_filters else None,
        write_sdf = write_sdf,
        mirror_output = mirror_output
    )

    if cplx is None or gen_mol is None:
        return None, None

    cplx_desc.cplx = cplx

    details = {
        'pmetric': task.get_total_likelihood(),
        'smiles': Chem.MolToSmiles(gen_mol),
        'gen_seq': task.get_generated_seq()
    }
    if write_sdf:
        details['gen_sdf'] = os.path.abspath(out_path.rstrip('.pdb') + '.sdf')

    return cplx_desc, details


def format_log(cplx_desc: ComplexDesc, details: dict, n: int):
    log = {
        'id': cplx_desc.id,
        'n': n,
        'pmetric': details['pmetric'],
        'smiles': details['smiles'],
        'gen_seq': details['gen_seq'],
        'tgt_chains': cplx_desc.tgt_chains,
        'lig_chains': cplx_desc.lig_chains,
        'gen_block_idx': cplx_desc.lig_block_ids,
    }
    if 'gen_sdf' in details:
        log['gen_sdf'] = details['gen_sdf']
    return log


def mirror_batch_outputs(batch_X, cplx_descs):
    batch_X = [mirror_coordinates(X) for X in batch_X]
    mirrored_cplx_cache = {}
    for cplx_desc in cplx_descs:
        cache_key = id(cplx_desc.cplx)
        if cache_key not in mirrored_cplx_cache:
            mirrored_cplx_cache[cache_key] = mirror_complex_coordinates(cplx_desc.cplx)
        cplx_desc.cplx = mirrored_cplx_cache[cache_key]
    return batch_X, cplx_descs


def _run_parallel(items, func, n_workers):
    if n_workers <= 1 or len(items) <= 1:
        return [func(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(n_workers, len(items))) as executor:
        return list(executor.map(func, items))


def _run_parallel_unordered(items, func, n_workers):
    if n_workers <= 1 or len(items) <= 1:
        for item in items:
            yield func(item)
        return
    with ThreadPoolExecutor(max_workers=min(n_workers, len(items))) as executor:
        futures = [executor.submit(func, item) for item in items]
        for future in as_completed(futures):
            yield future.result()


def _run_process_unordered(items, func, n_workers):
    if n_workers <= 1 or len(items) <= 1:
        for item in items:
            yield func(item)
        return
    with ProcessPoolExecutor(max_workers=min(n_workers, len(items))) as executor:
        futures = [executor.submit(func, item) for item in items]
        for future in as_completed(futures):
            yield future.result()


def _postprocess_final_item(args):
    (
        cplx_desc,
        template,
        S,
        X,
        A,
        ll,
        inter_bonds,
        intra_bonds,
        out_path,
        item_idx,
        n,
        check_validity,
        check_filters,
        write_sdf,
    ) = args
    cplx_desc, details = data_to_cplx(
        cplx_desc, template, S, X, A, ll, inter_bonds, intra_bonds, out_path,
        check_validity=check_validity,
        check_filters=check_filters,
        write_sdf=write_sdf,
        mirror_output=False
    )
    log = None if cplx_desc is None else format_log(cplx_desc, details, n)
    return item_idx, n, log, None


def generate_for_one_template(model, dataset, n_samples, batch_size, save_dir, device, sample_opt, output_sdf=False, mirror_chirality=False, n_workers=1):
    recorder = Recorder(dataset, n_samples, save_dir)
    tmp_save_dir = os.path.join(save_dir, 'tmp')
    n_cycles = 1 if dataset.config.name == 'Molecule' else 0    # at least reconstruct once for small molecules to rectify geometry
    #n_cycles = 2
    print_log(
        f'Generation loop starts: total={n_samples * len(dataset)}, batch_size={batch_size}, dataset_size={len(dataset)}',
        level='INFO'
    )
    batch_idx = 0
    while not recorder.is_finished():
        iter_start = time.time()
        batch_list = recorder.get_next_batch_list(batch_size)
        print_log(f'Batch {batch_idx} starts: actual_batch_size={len(batch_list)}', level='INFO')
        batch_items = [dataset[i] for i, _ in batch_list]
        batch = dataset.collate_fn(batch_items)
        
        with torch.no_grad():
            cplx_descs = batch.pop('cplx_desc')
            # to GPU
            batch = to_device(batch, device)
            # inference
            batch_S, batch_X, batch_A, batch_ll, batch_inter_bonds, batch_intra_bonds = model.sample(sample_opt=sample_opt, **batch)

        vae_batch_list = []
        if mirror_chirality and n_cycles == 0:
            batch_X, cplx_descs = mirror_batch_outputs(batch_X, cplx_descs)

        def postprocess_item(i):
            S, X, A, ll = batch_S[i], batch_X[i], batch_A[i], batch_ll[i]
            inter_bonds, intra_bonds = batch_inter_bonds[i], batch_intra_bonds[i]
            item_idx, n = batch_list[i]
            cplx_desc = cplx_descs[i]

            if n == 0:
                os.makedirs(os.path.join(tmp_save_dir, cplx_desc.id), exist_ok=True)
                os.makedirs(os.path.join(save_dir, cplx_desc.id), exist_ok=True)
                complex_to_pdb(cplx_desc.cplx, os.path.join(tmp_save_dir, cplx_desc.id, 'pocket.pdb'), cplx_desc.tgt_chains)

            if n_cycles == 0: out_path = os.path.join(save_dir, cplx_desc.id, str(n) + '.pdb')
            else: out_path = os.path.join(tmp_save_dir, cplx_desc.id, str(n) + '.pdb')
            final_output = n_cycles == 0
            cplx_desc, details = data_to_cplx(
                cplx_desc, dataset.config, S, X, A, ll, inter_bonds, intra_bonds, out_path,
                check_validity = dataset.config.name == 'Molecule' and final_output,
                check_filters = final_output,
                write_sdf = output_sdf if final_output else True,
                mirror_output = False
            )
            if cplx_desc is None:
                log = None
                assert n_cycles == 0  # only the last cycle has such possibility
            else: log = format_log(cplx_desc, details, n)
            if n_cycles == 0:
                data = None
            else:
                data = _get_item(
                    os.path.join(tmp_save_dir, cplx_desc.id, f'pocket.pdb'),
                    out_path.rstrip('.pdb') + '.sdf',
                    cplx_desc.tgt_chains
                )
                data['cplx_desc'] = cplx_desc
            return item_idx, n, log, data

        postprocess_items = list(range(len(cplx_descs)))
        num_success, num_failed = 0, 0
        if n_cycles == 0:
            postprocess_args = []
            for i in postprocess_items:
                item_idx, n = batch_list[i]
                cplx_desc = cplx_descs[i]
                if n == 0:
                    os.makedirs(os.path.join(tmp_save_dir, cplx_desc.id), exist_ok=True)
                    os.makedirs(os.path.join(save_dir, cplx_desc.id), exist_ok=True)
                    complex_to_pdb(cplx_desc.cplx, os.path.join(tmp_save_dir, cplx_desc.id, 'pocket.pdb'), cplx_desc.tgt_chains)
                postprocess_args.append((
                    cplx_desc,
                    dataset.config,
                    batch_S[i],
                    batch_X[i],
                    batch_A[i],
                    batch_ll[i],
                    batch_inter_bonds[i],
                    batch_intra_bonds[i],
                    os.path.join(save_dir, cplx_desc.id, str(n) + '.pdb'),
                    item_idx,
                    n,
                    dataset.config.name == 'Molecule',
                    True,
                    output_sdf,
                ))
            for item_idx, n, log, _ in _run_process_unordered(postprocess_args, _postprocess_final_item, n_workers):
                if log is None:
                    num_failed += 1
                else:
                    num_success += 1
                recorder.check_and_save(log, item_idx, n)
        else:
            postprocess_results = _run_parallel(postprocess_items, postprocess_item, n_workers)
            for _, _, _, data in postprocess_results:
                vae_batch_list.append(data)

        model_autoencoder = model.autoencoder
        for cyc_i in range(n_cycles):
            print_log(f'Cycle: {cyc_i}', level='DEBUG')
            final_cycle = cyc_i == n_cycles - 1
            batch = dataset.collate_fn(vae_batch_list)
            vae_batch_list = []
            with torch.no_grad():
                if final_cycle: batch['topo_generate_mask'] = torch.zeros_like(batch['generate_mask'])
                cplx_descs = batch.pop('cplx_desc')
                batch = to_device(batch, device)
                batch_S, batch_X, batch_A, batch_ll, batch_inter_bonds, batch_intra_bonds = model_autoencoder.generate(**batch)
            if mirror_chirality and final_cycle:
                batch_X, cplx_descs = mirror_batch_outputs(batch_X, cplx_descs)

            def postprocess_cycle_item(i):
                S, X, A, ll = batch_S[i], batch_X[i], batch_A[i], batch_ll[i]
                inter_bonds, intra_bonds = batch_inter_bonds[i], batch_intra_bonds[i]
                item_idx, n = batch_list[i]
                cplx_desc = cplx_descs[i]

                if final_cycle: out_path = os.path.join(save_dir, cplx_desc.id, str(n) + '.pdb')
                else: out_path = os.path.join(tmp_save_dir, cplx_desc.id, f'{n}_cyc{cyc_i}.pdb')
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                cplx_desc, details = data_to_cplx(
                    cplx_desc, dataset.config, S, X, A, ll, inter_bonds, intra_bonds, out_path,
                    check_validity = dataset.config.name == 'Molecule' and final_cycle,
                    check_filters = final_cycle,
                    write_sdf = output_sdf if final_cycle else True,
                    mirror_output = False
                )
                if cplx_desc is None:
                    log = None
                    assert final_cycle  # only the last cycle has such possibility
                else: log = format_log(cplx_desc, details, n)
                if final_cycle:
                    data = None
                else:
                    data = _get_item(
                        os.path.join(tmp_save_dir, cplx_desc.id, f'pocket.pdb'),
                        out_path.rstrip('.pdb') + '.sdf',
                        cplx_desc.tgt_chains
                    )
                    data['cplx_desc'] = cplx_desc
                return item_idx, n, log, data

            postprocess_items = list(range(len(cplx_descs)))
            if final_cycle:
                num_success, num_failed = 0, 0
                postprocess_args = []
                for i in postprocess_items:
                    item_idx, n = batch_list[i]
                    cplx_desc = cplx_descs[i]
                    out_path = os.path.join(save_dir, cplx_desc.id, str(n) + '.pdb')
                    os.makedirs(os.path.dirname(out_path), exist_ok=True)
                    postprocess_args.append((
                        cplx_desc,
                        dataset.config,
                        batch_S[i],
                        batch_X[i],
                        batch_A[i],
                        batch_ll[i],
                        batch_inter_bonds[i],
                        batch_intra_bonds[i],
                        out_path,
                        item_idx,
                        n,
                        dataset.config.name == 'Molecule',
                        True,
                        output_sdf,
                    ))
                for item_idx, n, log, _ in _run_process_unordered(postprocess_args, _postprocess_final_item, n_workers):
                    if log is None:
                        num_failed += 1
                    else:
                        num_success += 1
                    recorder.check_and_save(log, item_idx, n)
                print_log(
                    f'Batch {batch_idx} cycle {cyc_i} finished in {time.time() - iter_start:.2f}s: success={num_success}, failed={num_failed}, waiting={len(recorder.waiting_list)}',
                    level='INFO'
                )
            else:
                postprocess_results = _run_parallel(postprocess_items, postprocess_cycle_item, n_workers)
                for _, _, _, data in postprocess_results:
                    vae_batch_list.append(data)
        if n_cycles == 0:
            print_log(
                f'Batch {batch_idx} finished in {time.time() - iter_start:.2f}s: success={num_success}, failed={num_failed}, waiting={len(recorder.waiting_list)}',
                level='INFO'
            )
        batch_idx += 1

    print_log(f'Failed rate: {recorder.num_failed / recorder.num_generated}', level='DEBUG')
    shutil.rmtree(tmp_save_dir)


def main(args, opt_args):
    config = yaml.safe_load(open(args.config, 'r'))
    config = overwrite_values(config, opt_args)
    mirror_chirality = should_mirror_chirality(config)
    output_sdf = should_output_sdf(config)
    if mirror_chirality:
        print_log('chirality=D: mirroring input coordinates before generation and final outputs after generation', level='INFO')

    # load model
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

    sample_opt = config.get('sample_opt', {})
    
    # load dataset and dataloader
    batch_size = config.get('batch_size', 32)
    dataset_config = dict(config['dataset'])
    if 'pocket_threshold' in config and 'pocket_threshold' not in dataset_config:
        dataset_config['pocket_threshold'] = config['pocket_threshold']
    for template in config['templates']:
        print_log(f'Generating for template: {template}')
        out_dir = os.path.join(args.save_dir, template['class'], 'candidates')
        os.makedirs(out_dir, exist_ok=True)
        start = time.time()
        dataset = PDBDataset(**dataset_config, template_config=R.construct(template), mirror=mirror_chirality, n_workers=args.n_cpus)
        print_log(f'Dataset initialized in {time.time() - start:.2f}s', level='INFO')
        generate_for_one_template(model, dataset, config['n_samples'], batch_size, out_dir, device, sample_opt, output_sdf, mirror_chirality, args.n_cpus)


if __name__ == '__main__':
    args, opt_args = parse()
    print_log(f'Overwritting args: {opt_args}')
    setup_seed(12)
    main(args, opt_args)
