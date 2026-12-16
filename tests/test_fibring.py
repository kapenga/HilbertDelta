"""Standalone verification for FibRing Prime/Fibonacci Ring-Buffer Sparse Expander Bridges."""
from __future__ import annotations

import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hilbert_delta"))
from hilbert_fibring import FIB_PRIMES_16K, FibRingDown, FibRingUp, FibRingDriveAsym, make_ring_perm


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)

    # 1. Exact Bijection + Uniform 50/50 Slow/Fast Coverage across all 256 half-tiles (16K state)
    NT = 256
    is_slow = (torch.arange(NT) % 2) == 0
    for p in list(FIB_PRIMES_16K) + [127, 31]:
        perm, inv = make_ring_perm(NT, p)
        assert int(perm.unique().numel()) == NT
        assert torch.equal(inv[perm], torch.arange(NT))
        slow_ring = is_slow[perm].float().view(8, 32).mean(dim=1)
        assert float((slow_ring - 0.5).abs().max().item()) < 1e-6
    print("[1/3] Bijection + 50/50 Slow/Fast ring balance across all primes: PASS")

    # 2. Exact mathematical adjoint (transpose) check for FibRingUp (used in tied concept unbinding)
    for g, ov in [(2, 1), (4, 1), (8, 2), (16, 2)]:
        up = FibRingUp(2048, 8192, groups=g, overlap=ov, prime_out=FIB_PRIMES_16K[12], prime_in=1277).to(dev)
        x = torch.randn(2, 4, 2048, device=dev)
        y = torch.randn(2, 4, 8192, device=dev)
        lhs = float((y * up(x)).sum().item())
        rhs = float((x * up.forward_transpose(y)).sum().item())
        rel = abs(lhs - rhs) / max(1.0, abs(lhs))
        assert rel < 1e-5, f"Transpose mismatch G={g} O={ov}: rel={rel}"
    print("[2/3] Exact FibRingUp adjoint / transpose check (G=2,4,8,16): PASS")

    # 3. Forward + backward finite gradients for FibRingDown, FibRingUp, FibRingDriveAsym (G=2, O=1)
    x_h = torch.randn(2, 8, 16384, device=dev, requires_grad=True)
    x_m = torch.randn(2, 8, 512, device=dev, requires_grad=True)
    down = FibRingDown(16384, 768, groups=2, overlap=1, prime=127).to(dev)
    drv = FibRingDriveAsym(512, 16384, groups=2, overlap=1).to(dev)
    loss = down(x_h).pow(2).mean() + drv(x_m).pow(2).mean()
    loss.backward()
    assert torch.isfinite(x_h.grad).all() and torch.isfinite(x_m.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in list(down.parameters()) + list(drv.parameters()))
    print("[3/3] FibRingDown + FibRingDriveAsym forward/backward gradients: PASS")
    print("\nALL FIBRING STANDALONE CHECKS PASSED!")


if __name__ == "__main__":
    main()
