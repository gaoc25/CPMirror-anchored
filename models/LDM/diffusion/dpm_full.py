import torch
import torch.nn as nn
import torch.nn.functional as F
import functools
from tqdm.auto import tqdm

from torch.autograd import grad
from torch_scatter import scatter_mean, scatter_sum

from utils.gnn_utils import variadic_meshgrid, length_to_batch_id
from utils.nn_utils import SinusoidalTimeEmbeddings

from .transition import construct_transition
from ...modules.create_net import create_net
from ...modules.nn import MLP


def low_trianguler_inv(L):
    # L: [bs, 3, 3]
    L_inv = torch.linalg.solve_triangular(L, torch.eye(3).unsqueeze(0).expand_as(L).to(L.device), upper=False)
    return L_inv


class EpsilonNet(nn.Module):

    def __init__(
            self,
            input_size,
            hidden_size,
            encoder_type='EPT',
            opt={ 'n_layers': 3 }
        ):
        super().__init__()
        
        edge_embed_size = hidden_size // 4
        self.input_mlp = MLP(
            input_size + hidden_size * 2, # latent variable, cond embedding, time embedding
            hidden_size, hidden_size, 3
        )
        self.encoder = create_net(encoder_type, hidden_size, edge_embed_size, opt)
        self.hidden2input = nn.Linear(hidden_size, input_size)
        self.edge_embedding = nn.Embedding(2, edge_embed_size)
        self.time_embedding = SinusoidalTimeEmbeddings(hidden_size)

    def forward(
            self,
            H_noisy,
            X_noisy,
            cond_embedding,
            edges,
            edge_types,
            generate_mask,
            batch_ids,
            beta,
        ):
        """
        Args:
            H_noisy: (N, hidden_size)
            X_noisy: (N, 3)
            generate_mask: (N)
            batch_ids: (N)
            beta: (N)
        Returns:
            eps_H: (N, hidden_size)
            eps_X: (N, 3)
        """
        t_embed = self.time_embedding(beta)
        in_feat = torch.cat([H_noisy, cond_embedding, t_embed], dim=-1)
        in_feat = self.input_mlp(in_feat)
        edge_embed = self.edge_embedding(edge_types)
        block_ids = torch.arange(in_feat.shape[0], device=in_feat.device)
        
        next_H, next_X = self.encoder(in_feat, X_noisy, block_ids, batch_ids, edges, edge_embed)

        # equivariant vector features changes
        eps_X = next_X - X_noisy
        eps_X = torch.where(generate_mask[:, None].expand_as(eps_X), eps_X, torch.zeros_like(eps_X)) 

        # invariant scalar features changes
        next_H = self.hidden2input(next_H)
        eps_H = next_H - H_noisy
        eps_H = torch.where(generate_mask[:, None].expand_as(eps_H), eps_H, torch.zeros_like(eps_H))

        return eps_H, eps_X


class FullDPM(nn.Module):

    def __init__(
        self, 
        latent_size,
        hidden_size,
        num_steps, 
        trans_pos_type='Diffusion',
        trans_seq_type='Diffusion',
        encoder_type='EPT',
        trans_pos_opt={}, 
        trans_seq_opt={},
        encoder_opt={},
    ):
        super().__init__()
        self.eps_net = EpsilonNet(latent_size, hidden_size, encoder_type, encoder_opt)
        self.num_steps = num_steps
        self.trans_x = construct_transition(trans_pos_type, num_steps, trans_pos_opt)
        self.trans_h = construct_transition(trans_seq_type, num_steps, trans_seq_opt)

    @torch.no_grad()
    def _get_edges(self, chain_ids, batch_ids, lengths):
        row, col = variadic_meshgrid(
            input1=torch.arange(batch_ids.shape[0], device=batch_ids.device),
            size1=lengths,
            input2=torch.arange(batch_ids.shape[0], device=batch_ids.device),
            size2=lengths,
        ) # (row, col)
        
        is_ctx = chain_ids[row] == chain_ids[col]
        is_inter = ~is_ctx
        ctx_edges = torch.stack([row[is_ctx], col[is_ctx]], dim=0) # [2, Ec]
        inter_edges = torch.stack([row[is_inter], col[is_inter]], dim=0) # [2, Ei]
        edges = torch.cat([ctx_edges, inter_edges], dim=-1)
        edge_types = torch.cat([torch.zeros_like(ctx_edges[0]), torch.ones_like(inter_edges[0])], dim=0)
        return edges, edge_types
    
    def forward(
            self,
            H_0,                # [Nblock, latent size]
            X_0,                # [Nblock, 3]
            cond_embedding,     # [Nblock, hidden size], conditional embedding
            chain_ids,          # [Nblock]
            generate_mask,      # [Nblock]
            lengths,            # [batch size]
            t=None
        ):
        # if L is not None:
        #     L = L / self.std
        batch_ids = length_to_batch_id(lengths)
        batch_size = batch_ids.max() + 1
        if t == None: # sample time step
            t = torch.randint(0, self.num_steps + 1, (batch_size,), dtype=torch.long, device=H_0.device)

        X_noisy, eps_X = self.trans_x.add_noise(X_0, generate_mask, batch_ids, t)
        H_noisy, eps_H = self.trans_h.add_noise(H_0, generate_mask, batch_ids, t)

        edges, edge_types = self._get_edges(chain_ids, batch_ids, lengths)

        beta = self.trans_x.get_timestamp(t)[batch_ids]  # [N]
        eps_H_pred, eps_X_pred = self.eps_net(
            H_noisy, X_noisy, cond_embedding, edges, edge_types, generate_mask, batch_ids, beta
        )

        loss_dict = {}

        # equivariant vector feature loss
        loss_X = F.mse_loss(eps_X_pred[generate_mask], eps_X[generate_mask], reduction='none').sum(dim=-1)  # (Ntgt * n_latent_channel)
        loss_X = loss_X.sum() / (generate_mask.sum().float() + 1e-8)
        loss_dict['X'] = loss_X

        # invariant scalar feature loss
        loss_H = F.mse_loss(eps_H_pred[generate_mask], eps_H[generate_mask], reduction='none').sum(dim=-1)  # [N]
        loss_H = loss_H.sum() / (generate_mask.sum().float() + 1e-8)
        loss_dict['H'] = loss_H

        return loss_dict

    @torch.no_grad()
    def sample(
            self,
            H,
            X,
            cond_embedding,
            chain_ids,
            generate_mask,
            lengths,
            pbar=False,
            # energy_func=None,
            # energy_lambda=0.01,
            # --- Anchor parameters ---
            anchor_mask=None,           # [Nblock] bool, hard-mode anchors
            anchor_clean_Zx=None,       # [Nblock, 3], target Zx in latent space for anchors
            anchor_noise=None,          # [Nblock, 3], shared noise vector for anchors
            anchor_soft_mask=None,      # [Nblock] bool, soft-guidance nodes
            anchor_soft_target=None,    # [Nblock, 3], target Zx for soft guidance
            anchor_soft_weight=1.0,     # guidance weight for soft mode
        ):
        """
        Args:
            H: contextual hidden states, (N, latent_size)
            X: contextual atomic coordinates, (N, 14, 3)
            L: cholesky decomposition of the covariance matrix \Sigma=LL^T, (bs, 3, 3)
            energy_func: guide diffusion towards lower energy landscape

            Hard anchor mode: fixed nodes follow the exact DDPM forward trajectory in reverse,
                Zx(t) = sqrt(ᾱ_t) * clean_Zx + sqrt(1-ᾱ_t) * noise.
                The noise is shared across all samples in the batch so all generated peptides
                anchor at the same spatial position.
            Soft guidance mode: energy gradient pulls anchor nodes toward target during denoising.
                Uses the existing guidance interface in ContinuousTransition.denoise().
        """
        batch_ids = length_to_batch_id(lengths)

        # Set the orientation and position of residues to be predicted to random values
        X_rand = torch.randn_like(X) # [N, 3]
        X_init = torch.where(generate_mask[:, None].expand_as(X), X_rand, X)

        H_rand = torch.randn_like(H)
        H_init = torch.where(generate_mask[:, None].expand_as(H), H_rand, H)

        # Override anchor initial positions with shared noise (t=num_steps: ᾱ≈0, so X≈noise)
        if anchor_mask is not None:
            alpha_bar_T = self.trans_x.var_sched.alpha_bars[self.num_steps]
            c0_T = torch.sqrt(alpha_bar_T)
            c1_T = torch.sqrt(1.0 - alpha_bar_T)
            X_anchor_init = c0_T * anchor_clean_Zx + c1_T * anchor_noise
            X_init = torch.where(anchor_mask[:, None].expand_as(X), X_anchor_init, X_init)

        traj = {self.num_steps: (X_init, H_init)}
        if pbar:
            pbar = functools.partial(tqdm, total=self.num_steps, desc='Sampling')
        else:
            pbar = lambda x: x

        edges, edge_types = self._get_edges(chain_ids, batch_ids, lengths)

        for t in pbar(range(self.num_steps, 0, -1)):
            X_t, H_t = traj[t]
            X_t, H_t = torch.round(X_t, decimals=4), torch.round(H_t, decimals=4) # reduce numerical error

            # --- Hard anchor override at current timestep ---
            # EpsilonNet must see the anchor at its correct position so it can
            # properly condition the neighbouring (non-anchor) nodes.
            if anchor_mask is not None:
                alpha_bar_t = self.trans_x.var_sched.alpha_bars[t]
                c0_cur = torch.sqrt(alpha_bar_t)
                c1_cur = torch.sqrt(1.0 - alpha_bar_t)
                X_t = torch.where(
                    anchor_mask[:, None].expand_as(X_t),
                    c0_cur * anchor_clean_Zx + c1_cur * anchor_noise,
                    X_t
                )

            beta = self.trans_x.get_timestamp(t).view(1).repeat(X_t.shape[0])
            t_tensor = torch.full([X_t.shape[0], ], fill_value=t, dtype=torch.long, device=X_t.device)

            eps_H, eps_X = self.eps_net(
                H_t, X_t, cond_embedding, edges, edge_types, generate_mask, batch_ids, beta
            )

            H_next = self.trans_h.denoise(H_t, eps_H, generate_mask, batch_ids, t_tensor)

            # --- Soft guidance: compute energy gradient for anchor nodes ---
            soft_guidance = None
            if anchor_soft_mask is not None:
                soft_guidance = torch.zeros_like(X_t)
                soft_guidance[anchor_soft_mask] = X_t[anchor_soft_mask] - anchor_soft_target[anchor_soft_mask]

            X_next = self.trans_x.denoise(
                X_t, eps_X, generate_mask, batch_ids, t_tensor,
                guidance=soft_guidance,
                guidance_weight=anchor_soft_weight
            )

            # --- Hard anchor override at next timestep ---
            # After denoising, override anchor nodes to follow the exact trajectory.
            if anchor_mask is not None:
                alpha_bar_next = self.trans_x.var_sched.alpha_bars[t - 1]
                c0_next = torch.sqrt(alpha_bar_next)
                c1_next = torch.sqrt(1.0 - alpha_bar_next)
                X_next = torch.where(
                    anchor_mask[:, None].expand_as(X_next),
                    c0_next * anchor_clean_Zx + c1_next * anchor_noise,
                    X_next
                )

            traj[t-1] = (X_next, H_next)
            traj[t] = (traj[t][0].cpu(), traj[t][1].cpu()) # Move previous states to cpu memory.

        return traj