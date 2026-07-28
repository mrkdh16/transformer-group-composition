"""A 1-layer transformer for group composition.

The n x k input matrix X is consumed literally: the embedding is a contraction
X^T W_E over the group-element axis, so column j of X becomes token j. There are
no positional embeddings -- the groups are abelian, so the target is invariant to
column order and positional information is not needed.

LayerNorm is off by default. That is the convention in the mechanistic
interpretability work on this task (Nanda et al., Wei et al.) and it keeps the
later Fourier analysis of neuron preactivations free of a normalization confound.

Note on what this architecture can express: with no positional embedding, the
attention output at the last position is a weighted sum of value vectors, so the
residual stream there is v(g_k) + sum_j alpha_j v(g_j) -- a pooled sum in which
g_k is distinguished only by the residual connection. The MLP supplies the only
nonlinearity. So this model is close to a 2-layer MLP acting on a learned pooled
sum of the k inputs.

Positional encoding (``pos_encoding``) exists for the non-abelian case, where the
target is no longer invariant to column order:

  ``"none"``    the original setting. The model cannot see the order of the
                first k-1 columns at all, so its accuracy is capped -- see
                ``FiniteGroup.commuting_fraction``.
  ``"onehot"``  k extra residual dimensions carrying the identity matrix, i.e.
                column j is the concatenation [one-hot(g_j) ; e_j]. Zero learned
                parameters, and the k=2,3 readout still reads logits off the
                first n dimensions. This is the minimal scheme.
  ``"learned"`` the textbook version: a learned (k, d_model) matrix added to the
                residual stream.

Either way the position signal enters *additively*, so the value vector of slot j
is v(g_j) + p_j: the element-dependent part carries no position information. The
only route by which order can reach the output is therefore the attention
pattern -- which makes the ablations below a sharp test rather than a soft one.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    n: int                      # group order = vocab size = rows of X
    k: int                      # number of elements to compose = columns of X
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int | None = None    # defaults to 4 * d_model
    act: str = "relu"
    use_layernorm: bool = False
    causal: bool = False
    init_scale: float = 1.0
    no_embed: bool = False       # skip W_E/W_U; residual stream is the one-hot basis itself
    pos_encoding: str = "none"   # "none" | "onehot" (k appended dims) | "learned"
    pos_scale: float = 1.0       # magnitude of the one-hot position marker

    def __post_init__(self):
        if self.pos_encoding not in ("none", "onehot", "learned"):
            raise ValueError(f"unknown pos_encoding {self.pos_encoding!r}")
        if self.no_embed:
            # the one-hot rows are the residual stream; "onehot" widens it by k
            self.d_model = self.n + (self.k if self.pos_encoding == "onehot" else 0)
        elif self.pos_encoding == "onehot":
            raise ValueError("pos_encoding='onehot' is only defined with no_embed=True; "
                             "with an embedding matrix use 'learned'")
        if self.d_mlp is None:
            self.d_mlp = 4 * self.d_model
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} not divisible by n_heads={self.n_heads}")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_Q = nn.Parameter(torch.empty(cfg.n_heads, cfg.d_model, cfg.d_head))
        self.W_K = nn.Parameter(torch.empty(cfg.n_heads, cfg.d_model, cfg.d_head))
        self.W_V = nn.Parameter(torch.empty(cfg.n_heads, cfg.d_model, cfg.d_head))
        self.W_O = nn.Parameter(torch.empty(cfg.n_heads, cfg.d_head, cfg.d_model))
        for w in (self.W_Q, self.W_K, self.W_V, self.W_O):
            nn.init.normal_(w, std=cfg.init_scale / cfg.d_model**0.5)

    def forward(self, x: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        # x: (batch, k, d_model)
        q = torch.einsum("bkd,hde->bhke", x, self.W_Q)
        kk = torch.einsum("bkd,hde->bhke", x, self.W_K)
        v = torch.einsum("bkd,hde->bhke", x, self.W_V)
        scores = torch.einsum("bhqe,bhke->bhqk", q, kk) / self.cfg.d_head**0.5
        if self.cfg.causal:
            mask = torch.triu(torch.ones(x.shape[1], x.shape[1], device=x.device, dtype=torch.bool), 1)
            scores = scores.masked_fill(mask, float("-inf"))
        pattern = scores.softmax(dim=-1)
        z = torch.einsum("bhqk,bhke->bhqe", pattern, v)
        out = torch.einsum("bhqe,hed->bqd", z, self.W_O)
        if cache is not None:
            cache["attn_pattern"] = pattern
            cache["attn_out"] = out
        return out


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_in = nn.Parameter(torch.empty(cfg.d_model, cfg.d_mlp))
        self.b_in = nn.Parameter(torch.zeros(cfg.d_mlp))
        self.W_out = nn.Parameter(torch.empty(cfg.d_mlp, cfg.d_model))
        self.b_out = nn.Parameter(torch.zeros(cfg.d_model))
        nn.init.normal_(self.W_in, std=cfg.init_scale / cfg.d_model**0.5)
        nn.init.normal_(self.W_out, std=cfg.init_scale / cfg.d_mlp**0.5)
        self.act = {"relu": F.relu, "gelu": F.gelu, "quadratic": lambda z: z**2}[cfg.act]

    def forward(self, x: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        pre = x @ self.W_in + self.b_in
        post = self.act(pre)
        if cache is not None:
            cache["mlp_pre"] = pre       # (batch, k, d_mlp) -- neuron preactivations
            cache["mlp_post"] = post
        return post @ self.W_out + self.b_out


class OneLayerTransformer(nn.Module):
    """X (batch, n, k) -> logits (batch, n) read from the last column."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        if not cfg.no_embed:
            self.W_E = nn.Parameter(torch.empty(cfg.n, cfg.d_model))
            self.W_U = nn.Parameter(torch.empty(cfg.d_model, cfg.n))
            nn.init.normal_(self.W_E, std=cfg.init_scale / cfg.d_model**0.5)
            nn.init.normal_(self.W_U, std=cfg.init_scale / cfg.d_model**0.5)
        if cfg.pos_encoding == "learned":
            self.W_pos = nn.Parameter(torch.empty(cfg.k, cfg.d_model))
            nn.init.normal_(self.W_pos, std=cfg.init_scale / cfg.d_model**0.5)
        elif cfg.pos_encoding == "onehot":
            self.register_buffer("pos_marker", torch.eye(cfg.k) * cfg.pos_scale)
        self.attn = Attention(cfg)
        self.mlp = MLP(cfg)
        if cfg.use_layernorm:
            self.ln1 = nn.LayerNorm(cfg.d_model)
            self.ln2 = nn.LayerNorm(cfg.d_model)

    def forward(self, x: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        """x: (batch, n, k) one-hot matrix. Returns (batch, n) logits."""
        if self.cfg.no_embed:
            resid = x.permute(0, 2, 1)               # one-hot rows *are* the residual stream
        else:
            resid = torch.einsum("bnk,nd->bkd", x, self.W_E)
        if self.cfg.pos_encoding == "onehot":
            marker = self.pos_marker.to(resid.dtype).expand(resid.shape[0], -1, -1)
            resid = torch.cat([resid, marker], dim=-1)
        elif self.cfg.pos_encoding == "learned":
            resid = resid + self.W_pos
        if cache is not None:
            cache["embed"] = resid
        h = self.ln1(resid) if self.cfg.use_layernorm else resid
        resid = resid + self.attn(h, cache)
        if cache is not None:
            cache["resid_mid"] = resid
        h = self.ln2(resid) if self.cfg.use_layernorm else resid
        resid = resid + self.mlp(h, cache)
        if cache is not None:
            cache["resid_post"] = resid
        # with no_embed the residual stream *is* the logit vector; the appended
        # position dimensions are not logits, so they are dropped at the readout
        all_logits = resid[..., : self.cfg.n] if self.cfg.no_embed else resid @ self.W_U
        return all_logits[:, -1, :]                 # last column of the output

    def forward_from_idx(self, idx: torch.Tensor, n: int, cache: dict | None = None) -> torch.Tensor:
        """Convenience path taking (batch, k) indices; equivalent to one-hot input."""
        x = torch.zeros(idx.shape[0], n, idx.shape[1], device=idx.device)
        x.scatter_(1, idx.unsqueeze(1), 1.0)
        return self.forward(x, cache)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
