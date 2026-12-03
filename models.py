# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed, Mlp, Attention
from einops import rearrange
from typing import Tuple, List

class RMSNorm(nn.RMSNorm):
    """nn.RMSNorm evaluated in fp32. Under fp16 autocast (e.g. V100, no native bf16) x**2
    overflows as soon as |x| > 255, so the norm is the first place a NaN appears. Parameter
    names/shapes are identical to nn.RMSNorm, so old checkpoints load unchanged."""
    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return super().forward(x.float()).to(x.dtype)


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings


#################################################################################
#                                 Core SiT Model                                #
#################################################################################

class SiTBlock(nn.Module):
    """
    A SiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = RMSNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        xp = self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_msa.unsqueeze(1) * xp
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """
    The final layer of SiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


def power_of_2_closest_to_root(x: int):
    i = 1
    while (i * i < x):
        i <<= 1
    return i

def _cab_layer(q, mem, attn, ffn, norm1, norm2, legacy_residual=False, mod=None):
    """One cross-attention block (CAB): queries q read from memory mem, then a gated FFN.
    mod = (shift1, scale1, gate1, shift2, scale2, gate2), each (B, D), only for the adaLN-conditioned
    ablation; the modulation is zero-initialised so the conditioned CAB starts as the plain one."""
    if mod is None:
        q = q + norm1(attn.forward(q, mem, mem, need_weights=False)[0])
        h, gate = torch.chunk(ffn(q), 2, dim=-1)
        return (h if legacy_residual else q) + norm2(h) * gate
    sh1, sc1, g1, sh2, sc2, g2 = mod
    q = q + norm1(attn.forward(modulate(q, sh1, sc1), mem, mem, need_weights=False)[0]) * (1 + g1.unsqueeze(1))
    h, gate = torch.chunk(ffn(modulate(q, sh2, sc2)), 2, dim=-1)
    return q + norm2(h) * gate * (1 + g2.unsqueeze(1))


class QFormerBasedCompressor(nn.Module):
    def __init__(self, query_seqlen:int, model_dim:int, legacy_residual:bool=False,
                 branches:str="both", concat:str="channel", adaln:bool=False):
        """branches: both (default) | pool (pooled branch only) | query (learned queries only).
        concat:   channel (default; query k paired with cell k, then Wb: 2D -> D) |
                  seq (K/2 pooled cells followed by K/2 query outputs along the sequence, no Wb).
        adaln:    condition the CAB on c (ablation; zero-init, so it starts as the plain CAB)."""
        super().__init__()
        assert branches in ("both", "pool", "query"), branches
        assert concat in ("channel", "seq"), concat
        assert concat == "channel" or branches == "both", "seq concat needs both branches"
        # legacy_residual=True reproduces the pre-fix forward (the FFN output replaced the
        # attention stream instead of being added to it). Only for old checkpoints.
        self.legacy_residual = legacy_residual
        self.branches, self.concat = branches, concat
        n_pool = n_q = query_seqlen
        if concat == "seq":
            n_pool = query_seqlen // 2
            n_q = query_seqlen - n_pool
        if branches == "pool":
            n_q = 0
        if branches == "query":
            n_pool = 0
        self.n_pool, self.n_q = n_pool, n_q
        self.grid = None
        if n_q:
            self.query = nn.Parameter(torch.randn([n_q, model_dim]))
        if n_pool:
            wq = power_of_2_closest_to_root(n_pool)
            hq = n_pool // wq
            assert hq * wq == n_pool, f"{n_pool} pooled cells do not form a grid"
            self.grid = (hq, wq)
            self.pool = nn.Sequential(nn.Conv2d(model_dim, model_dim, kernel_size=(3,3), padding=(1,1)), nn.AdaptiveAvgPool2d((hq, wq)))
        if n_q:
            self.ffn = nn.ModuleList([
                Mlp(in_features=model_dim, hidden_features=model_dim*2, out_features=model_dim*2, act_layer=nn.SiLU, drop=0)
                for _ in range(1)])
            self.attn = nn.ModuleList([nn.MultiheadAttention(model_dim, model_dim>>6, bias=True, add_bias_kv=True, batch_first=True) for _ in range(1)])
            self.norm1 = nn.ModuleList([RMSNorm(model_dim) for _ in range(1)])
            self.norm2 = nn.ModuleList([RMSNorm(model_dim) for _ in range(1)])
            self.ada = nn.Sequential(nn.SiLU(), nn.Linear(model_dim, 6 * model_dim)) if adaln else None
        if branches == "both" and concat == "channel":
            self.blend = nn.Linear(2 * model_dim, model_dim)

    @property
    def is_default(self):
        return self.branches == "both" and self.concat == "channel"

    def forward(self, x:torch.Tensor, num_queries:int=None, c:torch.Tensor=None):
        """num_queries=K < query_seqlen uses only the first K queries (nested prefix) and a
        K-cell pooled grid; K = query_seqlen (or None) is exactly the original forward.
        c: conditioning, only read by the adaLN-conditioned ablation."""
        B, L, D = x.shape
        K_max = self.n_q if self.n_q else self.n_pool
        K = K_max if num_queries is None else int(num_queries)
        assert K == K_max or self.is_default, "token budgets need the default compressor"
        assert 0 < K <= K_max, f"num_queries={K} outside 1..{K_max}"
        wl = power_of_2_closest_to_root(L)

        r = None
        if self.n_pool:
            r = rearrange(x, "B (H W) C -> B C H W", W=wl)
            if K == K_max:
                r = self.pool(r)
            else:
                wq = power_of_2_closest_to_root(K)
                hq = K // wq
                assert hq * wq == K, f"num_queries={K} does not form a grid (use powers of two)"
                r = F.adaptive_avg_pool2d(self.pool[0](r), (hq, wq))
            r = rearrange(r, "B C H W -> B (H W) C")
            if not self.n_q:
                return r
        q = self.query[:K].expand((B, -1, -1))
        mod = None
        if self.ada is not None:
            assert c is not None, "the adaLN-conditioned compressor needs c"
            mod = self.ada(c).chunk(6, dim=-1)
        for ffn, attn, norm1, norm2 in zip(self.ffn, self.attn, self.norm1, self.norm2):
            q = _cab_layer(q, x, attn, ffn, norm1, norm2, self.legacy_residual, mod)
        if r is None:
            return q
        if self.concat == "seq":
            return torch.cat([r, q], dim=1)
        return self.blend(torch.cat([r, q], dim=-1))


class QFormerBasedCompressorV2(nn.Module):
    """Content-adaptive compressor (V2). Same interface/output as V1, but *selection* is
    content-aware instead of fixed: (1) FiLM-conditioned queries adapt to each image's
    global content, (2) a per-input-token importance logit biases the cross-attention —
    a soft, differentiable analogue of routing's 'which tokens matter'. Both signals are
    zero-initialised, so at init V2 behaves like a plain cross-attn compressor (stable,
    ~V1) and only becomes content-adaptive as training finds it useful."""
    def __init__(self, query_seqlen:int, model_dim:int, num_layers:int=1):
        super().__init__()
        self.query_seqlen = query_seqlen
        self.base_query = nn.Parameter(torch.empty(query_seqlen, model_dim))
        nn.init.trunc_normal_(self.base_query, std=0.02)
        # (1) image-conditioned FiLM on the queries (D -> 2D; zero-init => identity at start)
        self.query_film = nn.Sequential(nn.Linear(model_dim, model_dim), nn.SiLU(),
                                        nn.Linear(model_dim, 2 * model_dim))
        # (2) per-input-token importance logit (zero-init => uniform attention at start)
        self.importance = nn.Linear(model_dim, 1)
        # structural avg-pool prior branch (same as V1)
        wq = power_of_2_closest_to_root(query_seqlen)
        hq = query_seqlen // wq
        self.pool = nn.Sequential(nn.Conv2d(model_dim, model_dim, kernel_size=(3,3), padding=(1,1)),
                                  nn.AdaptiveAvgPool2d((hq, wq)))
        # add_bias_kv=False so the importance attn_mask aligns with exactly L keys (no +1 bias token)
        self.attn = nn.ModuleList([nn.MultiheadAttention(model_dim, model_dim>>6, bias=True, add_bias_kv=False, batch_first=True) for _ in range(num_layers)])
        self.ffn = nn.ModuleList([Mlp(in_features=model_dim, hidden_features=model_dim*2, out_features=model_dim*2, act_layer=nn.SiLU, drop=0) for _ in range(num_layers)])
        self.norm1 = nn.ModuleList([RMSNorm(model_dim) for _ in range(num_layers)])
        self.norm2 = nn.ModuleList([RMSNorm(model_dim) for _ in range(num_layers)])
        self.blend = nn.Linear(2 * model_dim, model_dim)
        self._zero_adaptive()

    def _zero_adaptive(self):
        # zero-init the content-adaptive heads so V2 starts == a plain cross-attn compressor.
        # Re-called by SiT.initialize_weights() because its global xavier apply() overwrites these.
        nn.init.zeros_(self.query_film[-1].weight); nn.init.zeros_(self.query_film[-1].bias)
        nn.init.zeros_(self.importance.weight); nn.init.zeros_(self.importance.bias)

    def forward(self, x:torch.Tensor):
        B, L, D = x.shape
        # (1) content-conditioned queries: q = base * (1 + scale(ctx)) + shift(ctx)
        ctx = x.mean(dim=1)                                          # (B, D) global summary
        scale, shift = torch.chunk(self.query_film(ctx), 2, dim=-1)  # (B, D) each
        q = self.base_query.unsqueeze(0) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)  # (B, Q, D)
        # (2) importance -> additive bias on attention logits (B*heads, Q, L)
        imp = self.importance(x).squeeze(-1)                        # (B, L) per-key logit
        nH = self.attn[0].num_heads
        attn_bias = imp[:, None, :].expand(B, self.query_seqlen, L).repeat_interleave(nH, dim=0)
        # structural pooled prior
        wl = power_of_2_closest_to_root(L)
        r = rearrange(x, "B (H W) C -> B C H W", W=wl)
        r = rearrange(self.pool(r), "B C H W -> B (H W) C")
        for attn, ffn, norm1, norm2 in zip(self.attn, self.ffn, self.norm1, self.norm2):
            a = attn.forward(q, x, x, attn_mask=attn_bias, need_weights=False)[0]
            q = q + norm1(a)
            h, gate = torch.chunk(ffn(q), 2, dim=-1)
            q = q + norm2(h) * gate
        return self.blend(torch.cat([r, q], dim=-1))


class QFormerBasedCompressorV3(nn.Module):
    """Hard top-k routing compressor (V3). Like V2, but the importance signal makes a
    DISCRETE selection: only the top-K most important input tokens are kept, and the
    queries compress over that subset (closest to TREAD-style routing). A straight-through
    estimator routes gradient to the importance head for the KEPT tokens so it learns what
    to select. The avg-pool prior still runs over ALL tokens, so the low-freq skip stays
    complete even for dropped tokens. keep_ratio controls how aggressive the routing is.

    Note: at init the importance head is zero, so top-k ties resolve to the first K tokens
    (a mild spatial bias) — transient; it self-corrects once importance trains. STE gives
    gradient only to kept tokens (inherent to hard top-k); use V2 if that's too unstable."""
    def __init__(self, query_seqlen:int, model_dim:int, keep_ratio:float=0.5, num_layers:int=1):
        super().__init__()
        self.query_seqlen = query_seqlen
        self.keep_ratio = keep_ratio
        self.base_query = nn.Parameter(torch.empty(query_seqlen, model_dim))
        nn.init.trunc_normal_(self.base_query, std=0.02)
        self.query_film = nn.Sequential(nn.Linear(model_dim, model_dim), nn.SiLU(),
                                        nn.Linear(model_dim, 2 * model_dim))
        self.importance = nn.Linear(model_dim, 1)
        wq = power_of_2_closest_to_root(query_seqlen)
        hq = query_seqlen // wq
        self.pool = nn.Sequential(nn.Conv2d(model_dim, model_dim, kernel_size=(3,3), padding=(1,1)),
                                  nn.AdaptiveAvgPool2d((hq, wq)))
        self.attn = nn.ModuleList([nn.MultiheadAttention(model_dim, model_dim>>6, bias=True, add_bias_kv=False, batch_first=True) for _ in range(num_layers)])
        self.ffn = nn.ModuleList([Mlp(in_features=model_dim, hidden_features=model_dim*2, out_features=model_dim*2, act_layer=nn.SiLU, drop=0) for _ in range(num_layers)])
        self.norm1 = nn.ModuleList([RMSNorm(model_dim) for _ in range(num_layers)])
        self.norm2 = nn.ModuleList([RMSNorm(model_dim) for _ in range(num_layers)])
        self.blend = nn.Linear(2 * model_dim, model_dim)
        self._zero_adaptive()

    def _zero_adaptive(self):
        # zero-init the adaptive heads (re-called after SiT's global xavier apply()).
        nn.init.zeros_(self.query_film[-1].weight); nn.init.zeros_(self.query_film[-1].bias)
        nn.init.zeros_(self.importance.weight); nn.init.zeros_(self.importance.bias)

    def forward(self, x:torch.Tensor):
        B, L, D = x.shape
        # content-conditioned queries (same as V2)
        ctx = x.mean(dim=1)
        scale, shift = torch.chunk(self.query_film(ctx), 2, dim=-1)
        q = self.base_query.unsqueeze(0) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)  # (B, Q, D)
        # hard top-K selection over importance scores (K static for a fixed L -> compile-safe)
        s = self.importance(x).squeeze(-1)                          # (B, L)
        K = max(self.query_seqlen, int(round(L * self.keep_ratio)))
        topv, topi = torch.topk(s, K, dim=1)                        # (B, K)
        x_kept = torch.gather(x, 1, topi.unsqueeze(-1).expand(-1, -1, D))  # (B, K, D)
        # straight-through: forward multiplies by 1 (pure selection), backward routes grad
        # through the kept tokens' scores so importance learns what to keep.
        gate = torch.sigmoid(topv).unsqueeze(-1)                    # (B, K, 1)
        x_kept = x_kept * (1 + gate - gate.detach())
        # structural pooled prior over ALL tokens (skip stays complete)
        wl = power_of_2_closest_to_root(L)
        r = rearrange(x, "B (H W) C -> B C H W", W=wl)
        r = rearrange(self.pool(r), "B C H W -> B (H W) C")
        for attn, ffn, norm1, norm2 in zip(self.attn, self.ffn, self.norm1, self.norm2):
            a = attn.forward(q, x_kept, x_kept, need_weights=False)[0]
            q = q + norm1(a)
            h, gate2 = torch.chunk(ffn(q), 2, dim=-1)
            q = q + norm2(h) * gate2
        return self.blend(torch.cat([r, q], dim=-1))


class QFormerDecompressor(nn.Module):
    """[PE fix] Perceiver-IO positional decoder. Instead of padding the compressed tokens
    with a shared learned mask token and self-attending (position-blind: every recovered
    slot starts identical), we cross-attend a bank of *learned positional queries* into the
    compressed tokens. Each output token is anchored to its own spatial slot, so the
    decompressor can place recovered detail where it belongs -- E-MMDiT (arXiv:2510.27135)
    ablates this "Position Reinforcement on reconstructed tokens" as ~10% FID (24.78->22.42),
    and it matters even more here since the Q-Former compressor pools away all spatial layout.

    mode = posq (default, learned per-location queries) | mask (ablation: one learned mask token
    plus the fixed sin-cos position embedding of the trunk as the queries)."""
    def __init__(self, model_dim:int, max_seqlen:int=4096, legacy_residual:bool=False,
                 mode:str="posq", adaln:bool=False):
        super().__init__()
        assert mode in ("posq", "mask"), mode
        self.legacy_residual = legacy_residual   # see QFormerBasedCompressor
        self.mode = mode
        NUM_LAYERS = 1
        if mode == "posq":
            self.pos_query = nn.Parameter(torch.empty(max_seqlen, model_dim))
            nn.init.trunc_normal_(self.pos_query, std=0.02)
        else:
            self.mask_token = nn.Parameter(torch.empty(1, 1, model_dim))
            nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.cross = nn.ModuleList([
            nn.MultiheadAttention(model_dim, model_dim>>6, bias=True, add_bias_kv=True, batch_first=True)
            for _ in range(NUM_LAYERS)])
        self.ffn = nn.ModuleList([
            Mlp(in_features=model_dim, hidden_features=model_dim*4, out_features=model_dim*2, act_layer=nn.SiLU, drop=0)
            for _ in range(NUM_LAYERS)])
        self.norm1 = nn.ModuleList([RMSNorm(model_dim) for _ in range(NUM_LAYERS)])
        self.norm2 = nn.ModuleList([RMSNorm(model_dim) for _ in range(NUM_LAYERS)])
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(model_dim, 6 * model_dim)) if adaln else None


    def forward(self, x:torch.Tensor, original_seqlen:int, pos:torch.Tensor=None, c:torch.Tensor=None):
        B = x.shape[0]
        if self.mode == "posq":
            assert original_seqlen <= self.pos_query.shape[0], \
                f"decompressor pos_query bank ({self.pos_query.shape[0]}) too small for seqlen {original_seqlen}"
            q = self.pos_query[:original_seqlen].expand(B, -1, -1)   # (B, L, D) position queries
        else:
            assert pos is not None and pos.shape[1] == original_seqlen, "mask mode needs the (1, L, D) position embedding"
            q = (self.mask_token + pos).expand(B, -1, -1)
        mod = None
        if self.ada is not None:
            assert c is not None, "the adaLN-conditioned decompressor needs c"
            mod = self.ada(c).chunk(6, dim=-1)
        for cross, ffn, norm1, norm2 in zip(self.cross, self.ffn, self.norm1, self.norm2):
            q = _cab_layer(q, x, cross, ffn, norm1, norm2, self.legacy_residual, mod)   # queries -> compressed tokens
        return q
    
class SiT(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=1000,
        learn_sigma=False,
        query_seqlen:int=16,
        aux_recon:bool=False,
        aux_recon_weight:float=0.1,
        compressor_version:int=1,   # 1 = fixed pool+xattn (default); 2 = soft content-adaptive; 3 = hard top-k routing
        keep_ratio:float=0.5,       # V3 only: fraction of input tokens kept by the top-k router
        compress:bool=True,         # False = plain SiT trunk (no compressor/decompressor/fuser): the in-codebase baseline
        detailer:bool=True,         # False = drop the pooled-input skip before the final layer
        legacy_residual:bool=False, # True = pre-fix V1 compressor/decompressor forward (old checkpoints only)
        zero_init_final:bool=False, # True = zero-init the output layer like upstream SiT
        query_budgets=None,         # e.g. (8, 16, 32, 64): train one model for several token budgets (nested queries)
        budget_mode:str="uniform",  # uniform = random budget per sample; time = fewer tokens at high noise; time_rev = the opposite
        budget_jitter:float=0.0,    # time modes: std of the noise added to t before ranking (0 = strict)
        # ---- ablations (defaults = the paper's model; old checkpoints load unchanged) ----
        split:str=None,             # "H-C-T" blocks at full res / in the core / at full res, e.g. "3-6-3"; None = depth//6 at each end
        comp_branches:str="both",   # both | pool | query  (compressor branches)
        comp_concat:str="channel",  # channel | seq        (how the two branches are combined)
        decomp:str="posq",          # posq (learned positional queries) | mask (mask token + fixed PE) | nearest (nearest unpooling, no CAB)
        skip_fusion:bool=True,      # False: the tail reads the decompressor output only (X_tail = U)
        shortcut:str="avg",         # avg (patch average of x_t) | patch (second learned patch embedding)
        cab_adaln:bool=False,       # condition the compressor/decompressor CABs on c through adaLN
        bottleneck:str="qformer",   # qformer (ours) | merge (HDiT-style pixel-unshuffle merge + linear, linear split)
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        # [aux #1] bottleneck-autoencoder loss: the compressed tokens must reconstruct
        # the pre-compression features, pressuring the compressor to preserve
        # reconstructable detail so token reduction can be pushed past 75%.
        self.aux_recon = aux_recon
        self.aux_recon_weight = aux_recon_weight
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        
        self.compress = compress
        self.use_detailer = detailer
        self.zero_init_final = zero_init_final
        if split:
            h_, c_, t_ = (int(v) for v in str(split).split("-"))
            assert h_ + c_ + t_ == depth and h_ >= 0 and t_ >= 0 and c_ > 0, f"split {split} does not add up to depth {depth}"
            self.layer_landmarks = [h_, depth - t_]
        else:
            self.layer_landmarks = [depth // 6, depth - (depth // 6)]
        assert shortcut in ("avg", "patch"), shortcut
        assert decomp in ("posq", "mask", "nearest"), decomp
        assert bottleneck in ("qformer", "merge"), bottleneck
        self.shortcut = shortcut
        self.decomp = decomp
        self.skip_fusion = skip_fusion
        self.cab_adaln = cab_adaln
        self.bottleneck = bottleneck
        nondefault = (comp_branches != "both" or comp_concat != "channel" or decomp != "posq" or not skip_fusion
                      or cab_adaln or bottleneck != "qformer")
        assert not (nondefault and (query_budgets or aux_recon or compressor_version != 1)), \
            "the ablation switches are only implemented for the plain V1 model"
        assert not (decomp == "nearest" and comp_branches == "query"), "nearest unpooling needs the pooled layout"
        assert not (decomp == "nearest" and comp_concat == "seq"), "nearest unpooling needs one token per cell"
        self.query_budgets = tuple(sorted(int(k) for k in query_budgets)) if query_budgets else None
        self.budget_mode = budget_mode
        self.budget_jitter = budget_jitter
        self.budget = None          # inference budget, see set_budget()
        if self.query_budgets:
            assert compress and compressor_version == 1, "query_budgets needs the V1 compressor"
            assert not aux_recon, "query_budgets and aux_recon are not supported together"
            assert budget_mode in ("uniform", "time", "time_rev"), budget_mode
            assert query_seqlen == self.query_budgets[-1], "query_seqlen must equal the largest budget"

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        num_patches = self.x_embedder.num_patches
        # Will use fixed sin-cos embedding:
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.blocks = nn.ModuleList([
            SiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        ])
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        if detailer:
            if shortcut == "patch":
                self.detail_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
                self.detailer = nn.Linear(2 * hidden_size, hidden_size)
            else:
                self.detailer = nn.Linear(hidden_size + in_channels, hidden_size)
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        # The extra modules are only built when used, so the baseline's parameter count and
        # state_dict are those of a plain SiT.
        if compress and bottleneck == "merge":
            # HDiT-style merge: (fh x fw) neighbouring tokens -> one token (pixel-unshuffle + linear);
            # split = linear + pixel-shuffle. Same K, same core blocks and same skip fusion as ours.
            g = int(num_patches ** 0.5)
            wq = power_of_2_closest_to_root(query_seqlen)
            hq = query_seqlen // wq
            assert hq * wq == query_seqlen and g % hq == 0 and g % wq == 0, f"cannot merge {g}x{g} into {query_seqlen} tokens"
            self.merge_grid = (hq, wq, g // hq, g // wq)
            fhw = (g // hq) * (g // wq)
            self.merge_in = nn.Linear(fhw * hidden_size, hidden_size)
            self.merge_out = nn.Linear(hidden_size, fhw * hidden_size)
            if skip_fusion:
                self.fuser = nn.Linear(hidden_size * 2, hidden_size)
        elif compress:
            if compressor_version == 3:
                self.compressor = QFormerBasedCompressorV3(query_seqlen=query_seqlen, model_dim=hidden_size, keep_ratio=keep_ratio)
            elif compressor_version == 2:
                self.compressor = QFormerBasedCompressorV2(query_seqlen=query_seqlen, model_dim=hidden_size)
            else:
                self.compressor = QFormerBasedCompressor(query_seqlen=query_seqlen, model_dim=hidden_size, legacy_residual=legacy_residual,
                                                         branches=comp_branches, concat=comp_concat, adaln=cab_adaln)
            if decomp != "nearest":
                self.decompressor = QFormerDecompressor(hidden_size, legacy_residual=legacy_residual,
                                                        mode=decomp, adaln=cab_adaln)
            if skip_fusion:
                self.fuser = nn.Linear(hidden_size * 2, hidden_size)
        self.initialize_weights()
        

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)
        # adaLN of the conditioned CAB ablation: zero, so the conditioned CAB starts as the plain one
        for m in self.modules():
            if getattr(m, "ada", None) is not None:
                nn.init.constant_(m.ada[-1].weight, 0)
                nn.init.constant_(m.ada[-1].bias, 0)
        if self.compress and hasattr(self, "compressor"):
            if hasattr(self.compressor, 'query'):          # V1
                nn.init.normal_(self.compressor.query, 0, .02)
            if hasattr(self.compressor, '_zero_adaptive'):  # V2: re-zero FiLM/importance after xavier apply
                self.compressor._zero_adaptive()
        # decompressor.pos_query is trunc_normal_-initialised in its own __init__

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in SiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Upstream SiT also zero-inits the output layer; this fork dropped that, so it is opt-in.
        if self.zero_init_final:
            nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(self.final_layer.linear.weight, 0)
            nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    # ------------------------------------------------------------------ token budgets
    def set_budget(self, spec):
        """Number of bottleneck tokens used outside training.
        None = all queries; an int = fixed; "0.34:8,0.5:16,0.66:32,1:64" = K by time
        (first entry whose threshold is >= t; t=0 is noise, t=1 is data)."""
        if spec is None or isinstance(spec, int):
            self.budget = spec
        elif str(spec).replace(" ", "").isdigit():
            self.budget = int(spec)
        else:
            sched = sorted((float(a), int(b)) for a, b in (p.split(":") for p in str(spec).replace(" ", "").split(",")))
            self.budget = sched
        ks = [self.budget] if isinstance(self.budget, int) else [k for _, k in (self.budget or [])]
        for k in ks:
            self.compressor(torch.zeros(1, self.x_embedder.num_patches, self.pos_embed.shape[-1],
                                        device=self.pos_embed.device), k)   # fails early on a bad K
        return self

    def _budget_at(self, t):
        if self.budget is None or isinstance(self.budget, int):
            return self.budget
        t0 = float(t.flatten()[0])
        for thr, k in self.budget:
            if t0 <= thr:
                return k
        return self.budget[-1][1]

    # ------------------------------------------------------------------ forward pieces
    def _embed(self, x, t, y):
        b, _, h, w = x.shape
        hx = None
        if self.use_detailer and self.shortcut == "patch":
            hx = self.detail_embedder(x)
        elif self.use_detailer:
            hx = rearrange(x, "b c (h p) (w q) -> (b h w) c p q", p=self.patch_size, q=self.patch_size)
            hx = rearrange(self.pool(hx), "(b h w) c p q -> b (h p w q) c", h=h//self.patch_size, w=w//self.patch_size)
        x = self.x_embedder(x) + self.pos_embed  # (N, T, D), where T = H * W / patch_size ** 2
        c = self.t_embedder(t) + self.y_embedder(y, self.training)   # (N, D)
        return x, c, hx

    def _compress(self, x, c, num_queries=None):
        if self.bottleneck == "merge":
            hq, wq, fh, fw = self.merge_grid
            return self.merge_in(rearrange(x, "B (h fh w fw) D -> B (h w) (fh fw D)", h=hq, fh=fh, w=wq, fw=fw))
        if self.cab_adaln:
            return self.compressor(x, num_queries, c=c)
        return self.compressor(x) if num_queries is None else self.compressor(x, num_queries)

    def _decompress(self, z, c, L):
        if self.bottleneck == "merge":
            hq, wq, fh, fw = self.merge_grid
            return rearrange(self.merge_out(z), "B (h w) (fh fw D) -> B (h fh w fw) D", h=hq, fh=fh, w=wq, fw=fw)
        if self.decomp == "nearest":
            # token k of the core output belongs to cell k of the pooled grid: copy it to every
            # location of that cell (works for any K of the default compressor)
            K = z.shape[1]
            wq = power_of_2_closest_to_root(K)
            hq = K // wq
            g = int(L ** 0.5)
            u = rearrange(z, "B (h w) D -> B D h w", h=hq, w=wq)
            return rearrange(F.interpolate(u, size=(g, g), mode="nearest"), "B D H W -> B (H W) D")
        return self.decompressor(z, L, pos=self.pos_embed, c=c if self.cab_adaln else None)

    def _bottleneck(self, x, c, num_queries=None):
        """compress -> middle blocks on the short sequence -> decompress -> fuse with the skip."""
        r = x
        L = x.shape[1]
        z = self._compress(x, c, num_queries)
        aux = None
        # [aux #1] decode r straight back from the compressed tokens (bypassing the
        # transformer blocks) so compressor+decompressor form an autoencoder pair whose
        # bottleneck must retain reconstructable detail. Target is detached. Train-only.
        if self.training and self.aux_recon:
            aux = self.aux_recon_weight * nn.functional.mse_loss(self.decompressor(z, L), r.detach())
        for block in self.blocks[self.layer_landmarks[0]:self.layer_landmarks[1]]:
            z = block(z, c)
        z = self._decompress(z, c, L)
        if not self.skip_fusion:
            return z, aux
        return self.fuser(torch.cat([r, z], dim=-1)), aux

    def _nested_bottleneck(self, x, c, t):
        """Training with several budgets: the batch is split into len(budgets) equal groups and
        each group runs the bottleneck with its own K. Group sizes are fixed, so shapes are
        static. uniform: random groups. time: ranked by t, the noisiest group (small t) gets the
        fewest tokens. time_rev: the opposite (control)."""
        B = x.shape[0]
        if self.budget_mode == "uniform":
            perm = torch.randperm(B, device=x.device)
        else:
            key = t.float()
            if self.budget_jitter > 0:
                key = key + self.budget_jitter * torch.randn_like(key)
            perm = torch.argsort(key, descending=(self.budget_mode == "time_rev"))
        outs = [self._bottleneck(x[idx], c[idx], k)[0]
                for idx, k in zip(torch.tensor_split(perm, len(self.query_budgets)), self.query_budgets)]
        return torch.cat(outs, dim=0)[torch.argsort(perm)]

    def _tail(self, x, c, hx, start):
        for block in self.blocks[start:]:
            x = block(x, c)
        if self.use_detailer:
            x = self.detailer(torch.cat([x, hx], dim=-1))
        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
        return self.unpatchify(x)                 # (N, out_channels, H, W)

    def forward(self, x, t, y, num_queries=None):
        """
        Forward pass of SiT.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        y: (N,) tensor of class labels
        num_queries: bottleneck tokens for this call (overrides training budgets / set_budget)
        """
        x, c, hx = self._embed(x, t, y)
        if not self.compress:
            return self._tail(x, c, hx, 0)
        for block in self.blocks[:self.layer_landmarks[0]]:
            x = block(x, c)
        aux_recon_loss = None
        if num_queries is None and self.training and self.query_budgets:
            x = self._nested_bottleneck(x, c, t)
        else:
            if num_queries is None and not self.training:
                num_queries = self._budget_at(t)
            x, aux_recon_loss = self._bottleneck(x, c, num_queries)
        x = self._tail(x, c, hx, self.layer_landmarks[1])
        if aux_recon_loss is not None:
            return x, aux_recon_loss
        return x

    @staticmethod
    def _in_interval(t, interval):
        """interval = (lo, hi) in t (0 = noise, 1 = data); None = guide at every step."""
        if interval is None:
            return True
        t0 = float(t.flatten()[0])
        return interval[0] <= t0 <= interval[1]

    def forward_with_weak_guidance(self, x, t, y, guidance_scale, weak_queries, interval=None, weak_uncond=False):
        """Guide the model with a cheaper version of itself (fewer bottleneck tokens):
        out = weak + s * (full - weak).
        interval:    guide only for t in [lo, hi]; outside it a single plain forward (no extra cost).
        weak_uncond: the weak branch also drops the class label (as ELIT's cheap CFG); otherwise the
                     blocks before the compressor are shared and the extra cost is the middle + tail."""
        if not self._in_interval(t, interval):
            return self.forward(x, t, y)
        if weak_uncond:
            full = self.forward(x, t, y)
            weak = self.forward(x, t, torch.full_like(y, self.y_embedder.num_classes), num_queries=weak_queries)
            return weak + guidance_scale * (full - weak)
        x, c, hx = self._embed(x, t, y)
        for block in self.blocks[:self.layer_landmarks[0]]:
            x = block(x, c)
        outs = []
        for k in (self._budget_at(t), weak_queries):
            z, _ = self._bottleneck(x, c, k)
            outs.append(self._tail(z, c, hx, self.layer_landmarks[1]))
        full, weak = outs
        return weak + guidance_scale * (full - weak)

    def forward_with_cfg(self, x, t, y, cfg_scale, interval=None):
        """
        Forward pass of SiT, but also batches the unconSiTional forward pass for classifier-free guidance.
        interval = (lo, hi): guide only for t in [lo, hi]; outside it only the conditional half is run.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        if not self._in_interval(t, interval):
            out = self.forward(half, t[: len(half)], y[: len(half)])
            return torch.cat([out, out], dim=0)
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, y)
        # Guidance on every latent channel. (Upstream guides only the first 3 to reproduce its
        # released checkpoint; for models trained here that leaves the 4th channel unguided.)
        eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)


#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


#################################################################################
#                                   SiT Configs                                  #
#################################################################################

def SiT_XL_2(**kwargs):
    return SiT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def SiT_XL_4(**kwargs):
    return SiT(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)

def SiT_XL_8(**kwargs):
    return SiT(depth=28, hidden_size=1152, patch_size=8, num_heads=16, **kwargs)

def SiT_L_2(**kwargs):
    return SiT(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def SiT_L_4(**kwargs):
    return SiT(depth=24, hidden_size=1024, patch_size=4, num_heads=16, **kwargs)

def SiT_L_8(**kwargs):
    return SiT(depth=24, hidden_size=1024, patch_size=8, num_heads=16, **kwargs)

def SiT_B_2(**kwargs):
    return SiT(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def SiT_B_4(**kwargs):
    return SiT(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)

def SiT_B_8(**kwargs):
    return SiT(depth=12, hidden_size=768, patch_size=8, num_heads=12, **kwargs)

def SiT_S_2(**kwargs):
    return SiT(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def SiT_S_2_d7(**kwargs):     # shallow FLOP-matched baseline (Table III)
    return SiT(depth=7, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def SiT_S_2_w288(**kwargs):   # narrow FLOP-matched baseline (Table III); head dim 48
    return SiT(depth=12, hidden_size=288, patch_size=2, num_heads=6, **kwargs)

def SiT_S_2_d14(**kwargs):    # parameter-matched baseline (Table VII)
    return SiT(depth=14, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def SiT_S_4(**kwargs):
    return SiT(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)

def SiT_S_8(**kwargs):
    return SiT(depth=12, hidden_size=384, patch_size=8, num_heads=6, **kwargs)


SiT_models = {
    'SiT-XL/2': SiT_XL_2,  'SiT-XL/4': SiT_XL_4,  'SiT-XL/8': SiT_XL_8,
    'SiT-L/2':  SiT_L_2,   'SiT-L/4':  SiT_L_4,   'SiT-L/8':  SiT_L_8,
    'SiT-B/2':  SiT_B_2,   'SiT-B/4':  SiT_B_4,   'SiT-B/8':  SiT_B_8,
    'SiT-S/2':  SiT_S_2,   'SiT-S/4':  SiT_S_4,   'SiT-S/8':  SiT_S_8,
    'SiT-S/2-d7': SiT_S_2_d7, 'SiT-S/2-w288': SiT_S_2_w288, 'SiT-S/2-d14': SiT_S_2_d14,
}
