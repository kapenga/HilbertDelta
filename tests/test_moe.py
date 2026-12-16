"""Standalone verification for pure O(1) MoE modules (FineGrainedMoESwiGLU & RoutedMultiLensQuery)."""
from __future__ import annotations

import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hilbert_delta"))
from hilbert_moe import FineGrainedMoESwiGLU, RoutedMultiLensQuery


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)

    # 1. FineGrainedMoESwiGLU (1 shared + 8 routed top-2)
    moe = FineGrainedMoESwiGLU(d_model=768, d_shared=768, d_expert=384, n_experts=8, top_k=2, n_blocks=4).to(dev)
    x = torch.randn(2, 16, 768, device=dev, requires_grad=True)
    y, bal, usage = moe(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert abs(float(usage.sum().item()) - 1.0) < 1e-5
    (y.pow(2).mean() + 0.01 * bal).backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(moe.router.weight.grad).all()
    print(f"[1/2] FineGrainedMoESwiGLU (1 shared + 8 routed top-2): bal={bal.item():.4f} PASS")

    # 2. RoutedMultiLensQuery (4 lenses x rank-128 into 16,384-dim Hilbert vector)
    qlens = RoutedMultiLensQuery(d_read=768, d_hilbert=16384, n_lenses=4, rank=128).to(dev)
    x2 = torch.randn(2, 16, 768, device=dev, requires_grad=True)
    q_out, q_bal, q_use = qlens(x2)
    assert q_out.shape == (2, 16, 16384) and torch.isfinite(q_out).all()
    assert abs(float(q_use.sum().item()) - 1.0) < 1e-5
    (q_out.pow(2).mean() + 0.01 * q_bal).backward()
    assert torch.isfinite(x2.grad).all() and torch.isfinite(qlens.router.weight.grad).all()
    print(f"[2/2] RoutedMultiLensQuery (4 x rank-128 -> 16,384): bal={q_bal.item():.4f} PASS")
    print("\nALL MOE STANDALONE CHECKS PASSED!")


if __name__ == "__main__":
    main()
