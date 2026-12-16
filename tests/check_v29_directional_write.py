"""Executable design checks for the proposed v29 write. CPU, no checkpoint."""
import math
import torch

DT = torch.float64


def write(x, q, a, eta):
    return x + eta * (a - x @ q) * q


def feasible_write(x, q, a, eta, bound=3.0):
    """Project the requested scalar onto the feasible line segment first.

    This is a geometric reference, not a stability guarantee. Backpropagating
    through the active ceiling can amplify gradients. Inspect cap frequency.
    """
    r = x @ q
    v = torch.sign(a - r) * q
    slack = bound - v.sign() * x
    safe = torch.where(v == 0, torch.ones_like(v), v.abs())
    room = torch.where(v == 0, torch.inf, slack / safe).amin()
    return x + eta * torch.minimum((a-r).abs(), room) * v


def main():
    e, f = torch.eye(2, dtype=DT)
    q = (e+f) / math.sqrt(2)
    orth = (e-f) / math.sqrt(2)
    x = 2 * (e-f)
    y = write(x, q, 2., .9)
    assert y.max() > 3
    torch.testing.assert_close(y @ orth, x @ orth)
    torch.testing.assert_close(y @ q, torch.tensor(1.8, dtype=DT))
    print(f"box: [2, -2] -> {y.tolist()}")

    # q_t perpendicular to x_t on every step, a=2 and eta=1/2.
    # This can also be precomputed as a deterministic list of unit inputs.
    p = e.clone()
    for _ in range(1024):
        k = torch.stack((-p[1], p[0])) / p.norm()
        p = write(p, k, 2., .5)
    torch.testing.assert_close(p @ p, torch.tensor(1025., dtype=DT))
    print(f"rotating keys: norm 1 -> {p.norm():.6f} after 1024 writes")

    def coupled(z):
        # Illustrative coupling only. Fast reads slow, slow reads fast.
        slow, fast = z.chunk(2)
        a = 3 * torch.tanh(2 * (fast @ e) / 3)
        return torch.cat((write(slow, e, a, .9), .9 * fast + .1 * slow))

    j = torch.autograd.functional.jacobian(coupled, torch.zeros(4, dtype=DT))
    def norm(m):
        return torch.linalg.matrix_norm(m, ord=2).item()
    radius = torch.linalg.eigvals(j).abs().max()
    assert norm(j[:2, :2]) == 1 and radius > 1
    print(f"toy Jacobian: slow block {norm(j[:2,:2]):.4f}, "
          f"full norm {norm(j):.4f}, full spectral radius {radius:.4f}")

    # Same role e. Changing the fast name from +f to -f moves the address.
    new_key = (e-f) / math.sqrt(2)
    before = write(torch.zeros_like(q), q, 1., .9)
    after = write(before, new_key, -1., .9)
    torch.testing.assert_close(after @ q, before @ q)
    print(f"mixed keys: cosine {q @ new_key:.3f}, old projection "
          f"{before @ q:.2f} -> {after @ q:.2f}")
    # Basic range and direction checks for an optional geometric guard.
    gen = torch.Generator().manual_seed(2026)
    for m in (2, 16, 64):
        for trial in range(256):
            x = 6 * torch.rand(m, dtype=DT, generator=gen) - 3
            q = torch.randn(m, dtype=DT, generator=gen)
            if trial % 8 == 0:
                q[0] = 0.
            q = q / q.norm()
            a = 6 * torch.rand((), dtype=DT, generator=gen) - 3
            z = feasible_write(x, q, a, .98)
            assert z.abs().max() <= 3 + 1e-12
            torch.testing.assert_close(z-x, ((z-x) @ q)*q)
            torch.testing.assert_close(feasible_write(x, q, x @ q, .98), x)
    print("line-segment guard: 768 bounds, direction and no-op checks passed")


if __name__ == "__main__":
    main()
