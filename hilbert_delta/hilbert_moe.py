"""Pure O=1 Parallel-Readout MoE Modules for HilbertDelta v28 (ZERO extra recurrent state!).

1. FineGrainedMoESwiGLU (v28-M1 — DeepSeek-style 1 shared + E fine-grained routed top-k experts):
   - Matches exact active hidden width per token (e.g., 1 shared x 768 + top-2 of 8 x 384 = 1,536 active!).
   - Vectorized token-sort dispatch (only E contiguous cuBLAS GEMMs, zero per-token Python loops).
   - Standard Switch-style differentiable load-balancing loss (prevents expert collapse).

2. RoutedMultiLensQuery (v28-M2 — K low-rank specialized multiplicative query lenses into Psi_t):
   - Directly targets Astra's Discovery 3 & 4 (q_r * z drives +0.956 bpt overall & +1.916 bpt on brackets).
   - Factorized single-GEMM evaluation: concat(w_k * SiLU(V_k(hr))) @ U_cat -> [B, S, D] (zero loops!).
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def _swiglu(x: torch.Tensor) -> torch.Tensor:
    u, g = x.chunk(2, dim=-1)
    return F.silu(u) * g


class FineGrainedMoESwiGLU(nn.Module):
    """DeepSeek-style 1 shared SwiGLU + E fine-grained routed SwiGLU experts (top-k active per token)."""

    def __init__(
        self,
        d_model: int,
        d_shared: int = 768,
        d_expert: int = 384,
        n_experts: int = 8,
        top_k: int = 2,
        n_blocks: int = 4,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_shared = int(d_shared)
        self.d_expert = int(d_expert)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)

        # 1. Always-active shared expert (absorbs common grammar/glue so routed experts specialize!)
        self.sh_w13 = nn.Linear(d_model, 2 * d_shared, bias=False)
        self.sh_w2 = nn.Linear(d_shared, d_model, bias=False)
        nn.init.normal_(self.sh_w2.weight, std=0.015 / math.sqrt(float(n_blocks)))

        # 2. Router + E fine-grained routed experts
        self.router = nn.Linear(d_model, n_experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.exp_w13 = nn.Parameter(torch.empty(n_experts, 2 * d_expert, d_model))
        self.exp_w2 = nn.Parameter(torch.empty(n_experts, d_model, d_expert))
        nn.init.normal_(self.exp_w13, std=1.0 / math.sqrt(float(d_model)))
        nn.init.normal_(self.exp_w2, std=0.015 / math.sqrt(float(n_blocks)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (out [B,S,D], aux_balance_loss scalar, expert_usage [E] detached)."""
        dt = x.dtype
        B, S, D = x.shape
        N = B * S
        x_flat = x.reshape(N, D)

        # Shared expert path
        out = self.sh_w2(_swiglu(self.sh_w13(x_flat)))

        # Router logits & top-k probabilities
        logits = self.router(x_flat).float()
        probs = F.softmax(logits, dim=-1)  # [N, E]
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)  # [N, K]
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-6)).to(dt)

        # Switch load-balancing loss: E * sum_e (f_e * P_e) -> 1.0 when perfectly balanced
        with torch.no_grad():
            counts = torch.bincount(topk_idx.reshape(-1), minlength=self.n_experts).float()
            f_e = counts / max(1.0, float(N * self.top_k))
        P_e = probs.mean(dim=0)
        aux_loss = float(self.n_experts) * (f_e * P_e).sum()

        # Vectorized sort-by-expert dispatch (strictly E contiguous cuBLAS GEMMs!)
        flat_exp = topk_idx.reshape(-1)
        flat_w = topk_w.reshape(-1)
        flat_tok = torch.arange(N, device=x.device, dtype=torch.long).unsqueeze(1).expand(N, self.top_k).reshape(-1)

        order = torch.argsort(flat_exp, stable=True)
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]
        # Exact counts per expert on CPU (E=8 ints -> <5 us)
        cnt_list = counts.long().tolist()

        routed = torch.zeros_like(out)
        w13 = self.exp_w13.to(dt)
        w2 = self.exp_w2.to(dt)
        off = 0
        for e in range(self.n_experts):
            c = cnt_list[e]
            if c == 0:
                continue
            tok_e = sorted_tok[off:off + c]
            w_e = sorted_w[off:off + c].unsqueeze(-1)
            xe = x_flat.index_select(0, tok_e)
            ye = F.linear(_swiglu(F.linear(xe, w13[e])), w2[e]) * w_e
            routed.index_add_(0, tok_e, ye)
            off += c

        return (out + routed).view(B, S, D), aux_loss, f_e.detach()


class RoutedMultiLensQuery(nn.Module):
    """K specialized low-rank multiplicative query lenses routed per token into the ONE 16K vector Psi_t!

    Factorized single-GEMM forward:
      h_k = w_k * SiLU(V_k(hr))   [B, S, r]  for k = 0..K-1
      q_delta = U_cat(concat(h_0..h_{K-1}))   [B, S, D]
    Zero loops, zero extra recurrent state, full GPU GEMM efficiency!
    """

    def __init__(self, d_read: int, d_hilbert: int, n_lenses: int = 4, rank: int = 128):
        super().__init__()
        self.d_read = int(d_read)
        self.d_hilbert = int(d_hilbert)
        self.n_lenses = int(n_lenses)
        self.rank = int(rank)

        self.router = nn.Linear(d_read, n_lenses, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.down = nn.Linear(d_read, n_lenses * rank, bias=False)
        self.up = nn.Linear(n_lenses * rank, d_hilbert, bias=False)
        nn.init.normal_(self.down.weight, std=0.5 / math.sqrt(float(d_read)))
        # Small init so step 0 starts smoothly near v28-A's base query!
        nn.init.normal_(self.up.weight, std=0.05 / math.sqrt(float(n_lenses * rank)))

    def forward(self, hr_normed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (q_delta [B,S,D], aux_balance_loss scalar, lens_usage [K] detached)."""
        dt = hr_normed.dtype
        B, S, _ = hr_normed.shape
        logits = self.router(hr_normed).float()
        probs = F.softmax(logits, dim=-1)  # [B, S, K]

        # Encourage balanced multi-lens usage via squared-mean load penalty (K * sum_k P_k^2 -> 1.0)
        P_k = probs.mean(dim=(0, 1))
        aux_loss = float(self.n_lenses) * (P_k * P_k).sum()

        # Single fused factorized matmul: gate each lens's rank-r bottleneck by probs[..., k]
        h = F.silu(self.down(hr_normed)).view(B, S, self.n_lenses, self.rank)
        h_gated = (h * probs.to(dt).unsqueeze(-1)).reshape(B, S, self.n_lenses * self.rank)
        q_delta = self.up(h_gated)
        return q_delta, aux_loss, P_k.detach()
