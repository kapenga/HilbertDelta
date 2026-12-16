"""Fused 8K concept distance loss. One row per program, no vocabulary sampling."""
import torch
from torch.nn import functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _distance_ce_kernel(sim, radius, bias, tau, target, out, up, ds, dr, db, dt,
                        STRIDE: tl.constexpr, C: tl.constexpr, N: tl.constexpr,
                        BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, N)
    mask = j < C
    x = tl.load(sim + row * STRIDE + j, mask, 0.).to(tl.float32)
    b = tl.load(bias + j, mask, 0.).to(tl.float32)
    r = tl.load(radius + row).to(tl.float32)
    scale = tl.load(tau).to(tl.float32)
    y = tl.load(target + row)
    distance = 2. * r * x - (r * r + 1.)
    z = libdevice.tanh((distance * scale + b) / 30.)
    logits = tl.where(mask, 30. * z, -float('inf'))
    mx = tl.max(logits, 0)
    exp = tl.exp(logits - mx)
    denom = tl.sum(exp, 0)
    if BACKWARD:
        grad = (exp / denom - (j == y).to(tl.float32)) * tl.load(up + row)
        grad *= 1. - z * z
        tl.store(ds + row * STRIDE + j, grad * (2. * r * scale), mask)
        tl.store(db + row * C + j, grad, mask)
        tl.store(dr + row, tl.sum(grad * (x - r), 0) * (2. * scale))
        tl.store(dt + row, tl.sum(grad * distance, 0))
    else:
        correct = tl.sum(tl.where(j == y, logits, 0.), 0)
        tl.store(out + row, (mx - correct) + tl.log(denom))


class _DistanceCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sim, radius, bias, tau, target, classes):
        ctx.save_for_backward(sim, radius, bias, tau, target)
        ctx.classes = classes
        rows = target.numel()
        out = radius.new_empty(rows)
        _distance_ce_kernel[(rows,)](
            sim, radius, bias, tau, target, out, None, None, None, None, None,
            sim.size(-1), classes, triton.next_power_of_2(classes), False, num_warps=8)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, up):
        sim, radius, bias, tau, target = ctx.saved_tensors
        c, rows = ctx.classes, target.numel()
        ds = torch.empty_like(sim)
        if sim.size(-1) > c:
            ds[..., c:].zero_()
        dr, dt = torch.empty_like(radius), radius.new_empty(rows)
        db = bias.new_empty((rows, c))
        _distance_ce_kernel[(rows,)](
            sim, radius, bias, tau, target, None, up.contiguous(), ds, dr, db, dt,
            sim.size(-1), c, triton.next_power_of_2(c), True, num_warps=8)
        return ds, dr, F.pad(db.sum(0), (0, bias.numel()-c)).view_as(bias), dt.sum().view_as(tau), None, None


def concept_nll(core, direction, radius, targets, table, classes):
    """Same metric and 30-nat soft cap as compute_delta_distance_logits."""
    sim = F.linear(direction, table.to(direction.dtype))
    return _DistanceCE.apply(sim.contiguous(), radius.float().contiguous(),
                             core.concept_basin_bias.float().contiguous(),
                             core.metric_inv_tau.float().clamp(1., 40.),
                             targets.contiguous(), classes).view_as(targets)
