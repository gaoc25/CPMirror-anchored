#!/usr/bin/python
# -*- coding:utf-8 -*-
import torch
import torch.nn as nn
from torch_scatter import scatter_mean

from data.bioparse import VOCAB

import utils.register as R
from utils.oom_decorator import oom_decorator
from utils.nn_utils import SinusoidalPositionEmbedding
from utils.gnn_utils import length_to_batch_id, std_conserve_scatter_mean

from .diffusion.dpm_full import FullDPM
from ..IterVAE.model import CondIterAutoEncoder
from ..modules.nn import GINEConv, MLP


@R.register('LDMMolDesign')
class LDMMolDesign(nn.Module):

    def __init__(
            self,
            autoencoder_ckpt,
            latent_deterministic,
            hidden_size,
            num_steps,
            h_loss_weight=None,
            std=10.0,
            is_aa_corrupt_ratio=0.1,
            diffusion_opt={},
            default_cyclic_type='context'
        ):
        super().__init__()
        self.latent_deterministic = latent_deterministic

        self.autoencoder: CondIterAutoEncoder = torch.load(autoencoder_ckpt, map_location='cpu')
        for param in self.autoencoder.parameters():
            param.requires_grad = False
        self.autoencoder.eval()
        
        latent_size = self.autoencoder.latent_size

        # topo embedding
        self.bond_embed = nn.Embedding(5, hidden_size) # [None, single, double, triple, aromatic]
        self.atom_embed = nn.Embedding(VOCAB.get_num_atom_type(), hidden_size)
        self.topo_gnn = GINEConv(hidden_size, hidden_size, hidden_size, hidden_size)
        self.cyclic_type_embed = nn.Embedding(VOCAB.get_num_cyclic_type(), hidden_size)

        self.position_encoding = SinusoidalPositionEmbedding(hidden_size)
        self.is_aa_embed = nn.Embedding(2, hidden_size) # is or is not standard amino acid

        # condition embedding MLP
        self.cond_mlp = MLP(
            input_size=4 * hidden_size, # [position, topo, is_aa, cyclic_type]
            hidden_size=hidden_size,
            output_size=hidden_size,
            n_layers=3,
            dropout=0.1
        )

        self.diffusion = FullDPM(
            latent_size=latent_size,
            hidden_size=hidden_size,
            num_steps=num_steps,
            **diffusion_opt
        )
        if h_loss_weight is None:
            self.h_loss_weight = 3 / latent_size  # make loss_X and loss_H about the same size
        else:
            self.h_loss_weight = h_loss_weight
        self.register_buffer('std', torch.tensor(std, dtype=torch.float))
        self.is_aa_corrupt_ratio = is_aa_corrupt_ratio

        self.default_cyclic_type = default_cyclic_type

    @oom_decorator
    def forward(
            self,
            X,              # [Natom, 3], atom coordinates     
            S,              # [Nblock], block types
            A,              # [Natom], atom types
            bonds,          # [Nbonds, 3], chemical bonds, src-dst-type (single: 1, double: 2, triple: 3)
            position_ids,   # [Nblock], block position ids
            chain_ids,      # [Nblock], split different chains
            generate_mask,  # [Nblock], 1 for generation, 0 for context
            center_mask,    # [Nblock], 1 for used to calculate complex center of mass
            block_lengths,  # [Nblock], number of atoms in each block
            lengths,        # [batch_size]
            is_aa,          # [Nblock], 1 for amino acid (for determining the X_mask in inverse folding)
            cyclic_type=None,  # [Nblock], cyclci type from data
            id=None         # we accept this param here but don't do anything about this
        ):
        '''
            L: [bs, 3, 3], cholesky decomposition of the covariance matrix \Sigma = LL^T
        '''

        # encode latent_H_0 (N*d) and latent_X_0 (N*3)
        with torch.no_grad():
            self.autoencoder.eval()
            # encoding
            Zh, Zx, _, _, _, _, _, _ = self.autoencoder.encode(
                X, S, A, bonds, chain_ids, generate_mask, block_lengths, lengths, deterministic=self.latent_deterministic
            ) # [Nblock, d_latent], [Nblock, 3]

        position_embedding = self.position_encoding(position_ids)

        # normalize
        batch_ids = length_to_batch_id(lengths)
        Zx, centers = self._normalize_position(Zx, batch_ids, center_mask)

        topo_embedding = self.topo_embedding(A, bonds, length_to_batch_id(block_lengths), generate_mask)

        # is aa embedding (sample 50% for generation part)
        corrupt_mask = generate_mask & (torch.rand_like(is_aa, dtype=torch.float) < self.is_aa_corrupt_ratio)
        is_aa_embedding = self.is_aa_embed(
            torch.where(corrupt_mask, torch.zeros_like(is_aa), is_aa).long()
        )
        if cyclic_type is None:
            cyclic_type = torch.zeros_like(S)
        cyclic_embedding = self.cyclic_type_embed(cyclic_type.long())

        # condition embedding
        cond_embedding = self.cond_mlp(torch.cat([position_embedding, topo_embedding, is_aa_embedding, cyclic_embedding], dim=-1))

        loss_dict = self.diffusion.forward(
            H_0=Zh,
            X_0=Zx,
            cond_embedding=cond_embedding,
            chain_ids=chain_ids,
            generate_mask=generate_mask,
            lengths=lengths
        )

        # loss
        loss_dict['total'] = loss_dict['H'] * self.h_loss_weight + loss_dict['X']

        return loss_dict

    # def latent_geometry_guidance(self, X, generate_mask, batch_ids, tolerance=3, **kwargs):
    #     assert self.consec_dist_mean is not None and self.consec_dist_std is not None, \
    #            'Please run set_consec_dist(self, mean, std) to setup guidance parameters'
    #     return dist_energy(
    #         X, generate_mask, batch_ids,
    #         self.consec_dist_mean, self.consec_dist_std,
    #         tolerance=tolerance, **kwargs
    #     )

    def topo_embedding(self, A, bonds, block_ids, generate_mask):
        ctx_mask = ~generate_mask[block_ids]

        # only retain bonds in the context
        bond_select_mask = ctx_mask[bonds[:, 0]] & ctx_mask[bonds[:, 1]]
        bonds = bonds[bond_select_mask]

        # embed bond type
        edge_attr = self.bond_embed(bonds[:, 2])
        
        # embed atom type
        H = self.atom_embed(A)

        # get topo embedding
        topo_embedding = self.topo_gnn(H, bonds[:, :2].T, edge_attr) # [Natom]

        # aggregate to each block
        topo_embedding = std_conserve_scatter_mean(topo_embedding, block_ids, dim=0) # [Nblock]

        # set generation part to zero
        topo_embedding = torch.where(
            generate_mask[:, None].expand_as(topo_embedding),
            torch.zeros_like(topo_embedding),
            topo_embedding
        )

        return topo_embedding

    def _normalize_position(self, X, batch_ids, center_mask):
        # TODO: pass in centers from dataset, which might be better for antibody (custom center)
        centers = scatter_mean(X[center_mask], batch_ids[center_mask], dim=0, dim_size=batch_ids.max() + 1) # [bs, 3]
        centers = centers[batch_ids] # [N, 3]
        X = (X - centers) / self.std
        return X, centers

    def _unnormalize_position(self, X_norm, centers, batch_ids):
        X = X_norm * self.std + centers
        return X

    def _build_anchor_atom_constraint(self, anchor_config, X, block_ids, generate_mask, centers, batch_ids, block_lengths):
        """
        Build atom-level anchor constraints for the VAE decoder.

        For each anchor block, we create a mask over its atoms and compute
        target atom positions in real space. The VAE decoder will gently pull
        these atoms toward their targets during iterative refinement, preventing
        drift away from the user-specified anchor locations.

        Args:
            anchor_config: dict with 'residues' list
            X: [Natom, 3] atom coordinates (context, with generated zeroed out)
            block_ids: [Natom] mapping atoms to blocks
            generate_mask: [Nblock] 1 for generation blocks
            centers: [Nblock, 3] block-level centers
            batch_ids: [Nblock]
            block_lengths: [Nblock]

        Returns:
            (anchor_atom_mask, anchor_target_coords) or None
            anchor_atom_mask: [Natom, 1] float, 1.0 for anchor atoms
            anchor_target_coords: [Natom, 3], target positions in real space
        """
        gen_block_indices = torch.where(generate_mask)[0]
        n_gen_blocks = gen_block_indices.shape[0]
        device = X.device
        natom = X.shape[0]

        anchor_atom_mask = torch.zeros(natom, 1, dtype=torch.float, device=device)
        anchor_target_coords = torch.zeros(natom, 3, dtype=torch.float, device=device)

        has_anchor = False
        for entry in anchor_config.get('residues', []):
            blk_idx = entry['block_idx']
            if blk_idx < 0 or blk_idx >= n_gen_blocks:
                continue
            abs_idx = gen_block_indices[blk_idx].item()

            # Target position in real space
            target_xyz = torch.tensor(entry['target_xyz'], dtype=torch.float, device=device)

            # Find all atoms belonging to this anchor block
            atom_mask = (block_ids == abs_idx)
            if not atom_mask.any():
                continue

            has_anchor = True
            anchor_atom_mask[atom_mask] = 1.0

            # Each atom in the anchor block is pulled toward the user-specified
            # target position. The decoder will internally refine atom-level
            # geometry (bond lengths, angles) around this center.
            block_target = target_xyz.view(1, 3)
            n_atoms_in_block = atom_mask.sum().item()
            anchor_target_coords[atom_mask] = block_target.expand(n_atoms_in_block, 3)

        if not has_anchor:
            return None
        return (anchor_atom_mask, anchor_target_coords)

    @torch.no_grad()
    def sample(
            self,
            X,              # [Natom, 3], atom coordinates     
            S,              # [Nblock], block types
            A,              # [Natom], atom types
            bonds,          # [Nbonds, 3], chemical bonds, src-dst-type (single: 1, double: 2, triple: 3)
            position_ids,   # [Nblock], block position ids
            chain_ids,      # [Nblock], split different chains
            generate_mask,  # [Nblock], 1 for generation, 0 for context
            center_mask,    # [Nblock], 1 for calculating complex mass center
            block_lengths,  # [Nblock], number of atoms in each block
            lengths,        # [batch_size]
            is_aa,          # [Nblock], 1 for amino acid (for determining the X_mask in inverse folding)
            cyclic_type=None,
            sample_opt=None,
            return_tensor=False,
            topo_generate_mask=None,
        ):

        sample_opt = dict(sample_opt or {})
        vae_decode_n_iter = sample_opt.pop('vae_decode_n_iter', 10)
        sample_cyclic_type = sample_opt.get('cyclic_type', self.default_cyclic_type)
        anchor_config = sample_opt.pop('anchor', None)

        block_ids = length_to_batch_id(block_lengths)
        if topo_generate_mask is None:
            topo_generate_mask = generate_mask
        else:
            topo_generate_mask = topo_generate_mask.bool()

        # ensure there is no data leakage
        S = S.clone()
        X = X.clone()
        A = A.clone()
        S[topo_generate_mask] = 0
        X[generate_mask[block_ids]] = 0
        A[topo_generate_mask[block_ids]] = 0
        topo_known_atom_mask = ~topo_generate_mask[block_ids]
        bonds = bonds[topo_known_atom_mask[bonds[:, 0]] & topo_known_atom_mask[bonds[:, 1]]]

        # encoding context
        self.autoencoder.eval()
        Zh, Zx, _, signed_Zx_log_var, _, _, _, _ = self.autoencoder.encode(
            X, S, A, bonds, chain_ids, generate_mask, block_lengths, lengths, deterministic=self.latent_deterministic
        ) # [Nblock, d_latent], [Nblock, 3]

        # normalize
        batch_ids = length_to_batch_id(lengths)
        Zx, centers = self._normalize_position(Zx, batch_ids, center_mask)

        # --- Anchor processing ---
        # Build anchor tensors from user config. Anchors are specified as indices
        # into the generated blocks and target coordinates in real 3D space.
        # We convert to absolute block indices and normalised latent coordinates.
        anchor_kwargs = {}
        anchor_fix_aa = None  # list of (absolute_block_idx, aa_type_idx) for VAE decoder
        if anchor_config is not None:
            anchor_mode = anchor_config.get('mode', 'hard')
            anchor_residues = anchor_config.get('residues', [])
            gen_block_indices = torch.where(generate_mask)[0]  # absolute indices of generated blocks
            n_gen_blocks = gen_block_indices.shape[0]
            device = Zx.device

            if anchor_mode == 'hard':
                anchor_mask = torch.zeros(Zx.shape[0], dtype=torch.bool, device=device)
                anchor_clean_Zx = torch.zeros_like(Zx)
                anchor_noise = torch.zeros_like(Zx)
                anchor_fix_aa = []  # list of (abs_idx, aa_type_idx)

                for entry in anchor_residues:
                    blk_idx = entry['block_idx']  # relative index inside generated blocks
                    if blk_idx < 0 or blk_idx >= n_gen_blocks:
                        raise ValueError(
                            f'Anchor block_idx={blk_idx} out of range [0, {n_gen_blocks}) '
                            f'for {n_gen_blocks} generated blocks'
                        )
                    abs_idx = gen_block_indices[blk_idx].item()

                    # Normalise target from real space to latent space
                    target_xyz = torch.tensor(entry['target_xyz'], dtype=torch.float, device=device)
                    # Each sample in the batch has its own center; use the first (or broadcast later)
                    center = centers[abs_idx:abs_idx+1]  # [1, 3], the center used for this block
                    target_zx = (target_xyz - center) / self.std  # [1, 3]

                    anchor_mask[abs_idx] = True
                    anchor_clean_Zx[abs_idx] = target_zx.squeeze(0)
                    # Shared noise: one vector per anchor, same for all batch samples
                    anchor_noise[abs_idx] = torch.randn(3, device=device)

                    # Optional: fix amino acid type for this anchor residue
                    if 'fix_aa' in entry and entry['fix_aa'] is not None:
                        aa_name = entry['fix_aa'].upper()
                        aa_idx = VOCAB.abrv_to_idx(aa_name)
                        if aa_idx == VOCAB.abrv_to_idx('UNK'):
                            raise ValueError(
                                f'Unknown amino acid "{aa_name}". '
                                f'Use standard 3-letter codes like CYS, HIS, ALA, etc.'
                            )
                        anchor_fix_aa.append((abs_idx, aa_idx))

                # Expand anchor tensors for batch if needed (lengths > 1)
                # Currently anchor parameters are set per-block; same values apply to all batch items
                # because the noise is shared and targets are shared.

                anchor_kwargs['anchor_mask'] = anchor_mask
                anchor_kwargs['anchor_clean_Zx'] = anchor_clean_Zx
                anchor_kwargs['anchor_noise'] = anchor_noise

            elif anchor_mode == 'soft':
                soft_weight = anchor_config.get('soft_weight', 1.0)
                anchor_soft_mask = torch.zeros(Zx.shape[0], dtype=torch.bool, device=device)
                anchor_soft_target = torch.zeros_like(Zx)

                for entry in anchor_residues:
                    blk_idx = entry['block_idx']
                    if blk_idx < 0 or blk_idx >= n_gen_blocks:
                        raise ValueError(
                            f'Anchor block_idx={blk_idx} out of range [0, {n_gen_blocks})'
                        )
                    abs_idx = gen_block_indices[blk_idx].item()
                    target_xyz = torch.tensor(entry['target_xyz'], dtype=torch.float, device=device)
                    center = centers[abs_idx:abs_idx+1]
                    target_zx = (target_xyz - center) / self.std

                    anchor_soft_mask[abs_idx] = True
                    anchor_soft_target[abs_idx] = target_zx.squeeze(0)

                    if 'fix_aa' in entry and entry['fix_aa'] is not None:
                        if anchor_fix_aa is None:
                            anchor_fix_aa = []
                        aa_name = entry['fix_aa'].upper()
                        aa_idx = VOCAB.abrv_to_idx(aa_name)
                        if aa_idx == VOCAB.abrv_to_idx('UNK'):
                            raise ValueError(
                                f'Unknown amino acid "{aa_name}". '
                                f'Use standard 3-letter codes like CYS, HIS, ALA, etc.'
                            )
                        anchor_fix_aa.append((abs_idx, aa_idx))

                anchor_kwargs['anchor_soft_mask'] = anchor_soft_mask
                anchor_kwargs['anchor_soft_target'] = anchor_soft_target
                anchor_kwargs['anchor_soft_weight'] = soft_weight

        # topo embedding for structure prediction
        topo_embedding = self.topo_embedding(A, bonds, length_to_batch_id(block_lengths), topo_generate_mask)

        # position embedding
        position_embedding = self.position_encoding(position_ids)

        # is aa embedding
        is_aa_embedding = self.is_aa_embed(is_aa.long())

        if cyclic_type is None:
            cyclic_type_idx = VOCAB.cyclic_types.index(sample_cyclic_type)
            cyclic_types = torch.full_like(S, cyclic_type_idx, dtype=torch.long)
        else:
            cyclic_types = cyclic_type.long()

        cyclic_embedding = self.cyclic_type_embed(cyclic_types)

        # condition embedding
        cond_embedding = self.cond_mlp(torch.cat([position_embedding, topo_embedding, is_aa_embedding, cyclic_embedding], dim=-1))

        filtered_sample_opt = {k: v for k, v in sample_opt.items() if k != 'cyclic_type'}

        traj = self.diffusion.sample(
            H=Zh,
            X=Zx,
            cond_embedding=cond_embedding,
            chain_ids=chain_ids,
            generate_mask=generate_mask,
            lengths=lengths,
            **anchor_kwargs,
            **filtered_sample_opt
        )
        X_0, H_0 = traj[0]
        X_0 = torch.where(generate_mask[:, None].expand_as(X_0), X_0, Zx)
        H_0 = torch.where(generate_mask[:, None].expand_as(H_0), H_0, Zh)

        # unnormalize
        X_0 = self._unnormalize_position(X_0, centers, batch_ids)

        # Build anchor atom constraint for VAE decoder
        # This prevents the iterative refinement from drifting anchor residues
        # away from their specified target positions.
        anchor_atom_constraint = None
        if anchor_config is not None and len(anchor_config.get('residues', [])) > 0:
            anchor_atom_constraint = self._build_anchor_atom_constraint(
                anchor_config, X, block_ids, generate_mask, centers, batch_ids, block_lengths
            )

        # autodecoder decode
        return self.autoencoder.generate(
            X=X, S=S, A=A, bonds=bonds, position_ids=position_ids,
            chain_ids=chain_ids, generate_mask=generate_mask, block_lengths=block_lengths,
            lengths=lengths, is_aa=is_aa, given_latent=(H_0, X_0, None),
            n_iter=vae_decode_n_iter, topo_generate_mask=topo_generate_mask,
            anchor_fix_aa=anchor_fix_aa,
            anchor_atom_constraint=anchor_atom_constraint,
        )
