"""v16 recurrence on packed projection data. The carried state and reductions stay FP32."""
import math
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _scan(drive, e, alpha, f, initial, fresh, resets, states, grad, dd, de, da, df, di, dr,
          S: tl.constexpr, D: tl.constexpr, TILE: tl.constexpr, INV: tl.constexpr,
          BACKWARD: tl.constexpr):
    b = tl.program_id(1)
    j = tl.program_id(0) * TILE + tl.arange(0, TILE)
    a = tl.load(alpha + j)
    w = tl.load(f + j)
    start = tl.load(initial + b * D + j)
    base = tl.load(fresh + b * D + j)
    p = start
    carry = tl.full((TILE,), 0., tl.float32)
    dw = tl.full((TILE,), 0., tl.float32)
    dw_a = tl.full((TILE,), 0., tl.float32)
    dbase = tl.full((TILE,), 0., tl.float32)
    for it in range(S):
        t = S - it - 1 if BACKWARD else it
        row = b * S + t
        idx = row * D + j
        q = row * (4 * D) + j
        if BACKWARD:
            prev = tl.load(states + idx - D, t > 0, 0.)
            p = tl.where(t > 0, prev, start)
        reset = tl.load(resets + row) != 0
        p = tl.where(reset, base, p)
        emb = tl.load(e + idx).to(tl.float32)
        g = tl.sigmoid(tl.load(drive + q).to(tl.float32))
        x = tl.load(drive + q + D).to(tl.float32) + a * emb
        key = libdevice.tanh(tl.load(drive + q + D * 2).to(tl.float32))
        k = 1.5 * key
        v = tl.load(drive + q + D * 3).to(tl.float32)
        s = tl.sum(k * p, 0) * INV
        z = (x + w * p + v * s) * (1. / 3.)
        exp = tl.exp(tl.minimum(tl.maximum(2. * z, -20.), 20.))
        val = (exp - 1.) / (exp + 1.)
        delta = 3. * val - p
        if BACKWARD:
            h = carry + tl.load(grad + idx)
            u = h * g * (1. - val * val)
            ds = tl.sum(u * v, 0) * INV
            tl.store(dd + q, h * delta * g * (1. - g))
            tl.store(dd + q + D, u)
            tl.store(dd + q + 2 * D, ds * p * 1.5 * (1. - key * key))
            tl.store(dd + q + 3 * D, u * s)
            tl.store(de + idx, u * a)
            dw_a += u * emb
            dw += u * p
            carry = h * (1. - g) + u * w + ds * k
            dbase = tl.where(reset, dbase + carry, dbase)
            carry = tl.where(reset, 0., carry)
        else:
            p = p + g * delta
            tl.store(states + idx, p)
    if BACKWARD:
        tl.store(di + b * D + j, carry)
        tl.store(dr + b * D + j, dbase)
        tl.store(da + b * D + j, dw_a)
        tl.store(df + b * D + j, dw)


class PackedScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, drive, e, alpha, feedback, initial, fresh, resets, warps):
        b, s, d = e.shape
        assert d % 128 == 0 and drive.shape == (b, s, 4*d)
        assert alpha.numel() == feedback.numel() == d
        assert initial.shape == fresh.shape == (b,d) and resets.shape == (b,s)
        args = [t.contiguous() for t in (drive, e, alpha, feedback, initial, fresh, resets)]
        out = initial.new_empty(b, s, d)
        ctx.warps = warps
        _scan[(d//128,b)](*args, out, None, None, None, None, None, None, None,
                           s, d, 128, 1/math.sqrt(128), False, num_warps=warps)
        ctx.save_for_backward(*args, out)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        drive, e, alpha, feedback, initial, fresh, resets, out = ctx.saved_tensors
        b, s, d = e.shape
        dd, de = torch.empty_like(drive), torch.empty_like(e)
        da, df, di, dr = [torch.empty_like(initial) for _ in range(4)]
        _scan[(d//128,b)](*ctx.saved_tensors, grad.contiguous(), dd, de, da, df, di, dr,
                           s, d, 128, 1/math.sqrt(128), True, num_warps=ctx.warps)
        return dd, de, da.sum(0).view_as(alpha), df.sum(0).view_as(feedback), di, dr, None, None


@triton.jit
def _scan_holo(drive, e, alpha, f, initial, fresh, resets, states, grad, dd, de, da, df, di, dr,
               S: tl.constexpr, D: tl.constexpr, TILE: tl.constexpr, INV: tl.constexpr,
               BACKWARD: tl.constexpr):
    b = tl.program_id(1)
    j = tl.program_id(0) * TILE + tl.arange(0, TILE)
    a = tl.load(alpha + j)
    w = tl.load(f + j)
    start = tl.load(initial + b * D + j)
    base = tl.load(fresh + b * D + j)
    p = start
    carry = tl.full((TILE,), 0., tl.float32)
    dw = tl.full((TILE,), 0., tl.float32)
    dw_a = tl.full((TILE,), 0., tl.float32)
    dbase = tl.full((TILE,), 0., tl.float32)
    for it in range(S):
        t = S - it - 1 if BACKWARD else it
        row = b * S + t
        idx = row * D + j
        q = row * (5 * D) + j
        if BACKWARD:
            prev = tl.load(states + idx - D, t > 0, 0.)
            p = tl.where(t > 0, prev, start)
        reset = tl.load(resets + row) != 0
        p = tl.where(reset, base, p)
        emb = tl.load(e + idx).to(tl.float32)
        g = tl.sigmoid(tl.load(drive + q).to(tl.float32))
        x = tl.load(drive + q + D).to(tl.float32) + a * emb
        key = libdevice.tanh(tl.load(drive + q + D * 2).to(tl.float32))
        k = 1.5 * key
        v = tl.load(drive + q + D * 3).to(tl.float32)
        b_th = libdevice.tanh(tl.load(drive + q + D * 4).to(tl.float32))
        bind = 1.5 * b_th
        s = tl.sum(k * p, 0) * INV
        z = (x + (w + bind) * p + v * s) * (1. / 3.)
        exp = tl.exp(tl.minimum(tl.maximum(2. * z, -20.), 20.))
        val = (exp - 1.) / (exp + 1.)
        delta = 3. * val - p
        if BACKWARD:
            h = carry + tl.load(grad + idx)
            u = h * g * (1. - val * val)
            ds = tl.sum(u * v, 0) * INV
            tl.store(dd + q, h * delta * g * (1. - g))
            tl.store(dd + q + D, u)
            tl.store(dd + q + 2 * D, ds * p * 1.5 * (1. - key * key))
            tl.store(dd + q + 3 * D, u * s)
            tl.store(dd + q + 4 * D, u * p * 1.5 * (1. - b_th * b_th))
            tl.store(de + idx, u * a)
            dw_a += u * emb
            dw += u * p
            carry = h * (1. - g) + u * (w + bind) + ds * k
            dbase = tl.where(reset, dbase + carry, dbase)
            carry = tl.where(reset, 0., carry)
        else:
            p = p + g * delta
            tl.store(states + idx, p)
    if BACKWARD:
        tl.store(di + b * D + j, carry)
        tl.store(dr + b * D + j, dbase)
        tl.store(da + b * D + j, dw_a)
        tl.store(df + b * D + j, dw)


class PackedScanHolo(torch.autograd.Function):
    """v16 + Holographic Elementwise Binding (b_t * Psi_{t-1}) inside ONE indivisible vector."""
    @staticmethod
    def forward(ctx, drive, e, alpha, feedback, initial, fresh, resets, warps):
        b, s, d = e.shape
        assert d % 128 == 0 and drive.shape == (b, s, 5 * d)
        assert alpha.numel() == feedback.numel() == d
        assert initial.shape == fresh.shape == (b, d) and resets.shape == (b, s)
        args = [t.contiguous() for t in (drive, e, alpha, feedback, initial, fresh, resets)]
        out = initial.new_empty(b, s, d)
        ctx.warps = max(1, int(warps))
        _scan_holo[(d // 128, b)](*args, out, None, None, None, None, None, None, None,
                                  s, d, 128, 1 / math.sqrt(128), False, num_warps=ctx.warps)
        ctx.save_for_backward(*args, out)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        drive, e, alpha, feedback, initial, fresh, resets, out = ctx.saved_tensors
        b, s, d = e.shape
        dd, de = torch.empty_like(drive), torch.empty_like(e)
        da, df, di, dr = [torch.empty_like(initial) for _ in range(4)]
        _scan_holo[(d // 128, b)](*ctx.saved_tensors, grad.contiguous(), dd, de, da, df, di, dr,
                                  s, d, 128, 1 / math.sqrt(128), True, num_warps=ctx.warps)
        return dd, de, da.sum(0).view_as(alpha), df.sum(0).view_as(feedback), di, dr, None, None


def reference_packed_holo(drive, e, alpha, feedback, initial, fresh, resets):
    """Exact PyTorch reference for PackedScanHolo (for CPU Gate 0A & gradient verification)."""
    b, s, d = e.shape
    n_tiles = d // 128
    inv = 1.0 / math.sqrt(128.0)
    rates, values, keys, res_vals, binds = drive.chunk(5, dim=-1)
    g_all = torch.sigmoid(rates.float())
    x_all = values.float() + alpha.float() * e.float()
    k_all = 1.5 * torch.tanh(keys.float())
    v_all = res_vals.float()
    b_all = 1.5 * torch.tanh(binds.float())
    w = feedback.float()
    p = initial.float()
    fresh_f = fresh.float()
    outs = []
    for t in range(s):
        p = torch.where(resets[:, t, None], fresh_f, p)
        s_t = (k_all[:, t].view(b, n_tiles, 128) * p.view(b, n_tiles, 128)).sum(dim=-1, keepdim=True) * inv
        res_t = (v_all[:, t].view(b, n_tiles, 128) * s_t).view(b, d)
        cand = 3.0 * torch.tanh((x_all[:, t] + (w + b_all[:, t]) * p + res_t) / 3.0)
        p = p + g_all[:, t] * (cand - p)
        outs.append(p)
    return torch.stack(outs, dim=1)


@triton.jit
def _scan_cross_bind(
    drive, e, alpha, beta, f, initial, fresh, resets, states, grad,
    dd, de, da, dbe, df, di, dr,
    S: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr, INV: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    b = tl.program_id(1)
    tile_base = tl.program_id(0) * (2 * HALF)
    j0 = tile_base + tl.arange(0, HALF)
    j1 = tile_base + HALF + tl.arange(0, HALF)

    a0 = tl.load(alpha + j0);  a1 = tl.load(alpha + j1)
    be0 = tl.load(beta + j0);  be1 = tl.load(beta + j1)
    w0 = tl.load(f + j0);      w1 = tl.load(f + j1)
    start0 = tl.load(initial + b * D + j0); start1 = tl.load(initial + b * D + j1)
    base0 = tl.load(fresh + b * D + j0);    base1 = tl.load(fresh + b * D + j1)
    p0 = start0; p1 = start1

    carry0 = tl.full((HALF,), 0., tl.float32); carry1 = tl.full((HALF,), 0., tl.float32)
    dw0 = tl.full((HALF,), 0., tl.float32);    dw1 = tl.full((HALF,), 0., tl.float32)
    dw_a0 = tl.full((HALF,), 0., tl.float32);  dw_a1 = tl.full((HALF,), 0., tl.float32)
    dw_be0 = tl.full((HALF,), 0., tl.float32); dw_be1 = tl.full((HALF,), 0., tl.float32)
    dbase0 = tl.full((HALF,), 0., tl.float32); dbase1 = tl.full((HALF,), 0., tl.float32)

    for it in range(S):
        t = S - it - 1 if BACKWARD else it
        row = b * S + t
        idx0 = row * D + j0;     idx1 = row * D + j1
        q0 = row * (5 * D) + j0; q1 = row * (5 * D) + j1
        if BACKWARD:
            prev0 = tl.load(states + idx0 - D, t > 0, 0.)
            prev1 = tl.load(states + idx1 - D, t > 0, 0.)
            p0 = tl.where(t > 0, prev0, start0)
            p1 = tl.where(t > 0, prev1, start1)
        reset = tl.load(resets + row) != 0
        p0 = tl.where(reset, base0, p0)
        p1 = tl.where(reset, base1, p1)

        emb0 = tl.load(e + idx0).to(tl.float32); emb1 = tl.load(e + idx1).to(tl.float32)
        g0 = tl.sigmoid(tl.load(drive + q0).to(tl.float32))
        g1 = tl.sigmoid(tl.load(drive + q1).to(tl.float32))
        x0 = tl.load(drive + q0 + D).to(tl.float32) + a0 * emb0
        x1 = tl.load(drive + q1 + D).to(tl.float32) + a1 * emb1
        key0 = libdevice.tanh(tl.load(drive + q0 + D * 2).to(tl.float32)); k0 = 1.5 * key0
        key1 = libdevice.tanh(tl.load(drive + q1 + D * 2).to(tl.float32)); k1 = 1.5 * key1
        v0 = tl.load(drive + q0 + D * 3).to(tl.float32)
        v1 = tl.load(drive + q1 + D * 3).to(tl.float32)
        bth0 = libdevice.tanh(tl.load(drive + q0 + D * 4).to(tl.float32) + be0 * emb0); b0 = 1.5 * bth0
        bth1 = libdevice.tanh(tl.load(drive + q1 + D * 4).to(tl.float32) + be1 * emb1); b1 = 1.5 * bth1

        # Cross-partner holographic binding (b0 * p1, b1 * p0) + full 128-dim tile resonance s!
        s = (tl.sum(k0 * p0, 0) + tl.sum(k1 * p1, 0)) * INV
        z0 = (x0 + w0 * p0 + b0 * p1 + v0 * s) * (1. / 3.)
        z1 = (x1 + w1 * p1 + b1 * p0 + v1 * s) * (1. / 3.)

        exp0 = tl.exp(tl.minimum(tl.maximum(2. * z0, -20.), 20.)); val0 = (exp0 - 1.) / (exp0 + 1.)
        exp1 = tl.exp(tl.minimum(tl.maximum(2. * z1, -20.), 20.)); val1 = (exp1 - 1.) / (exp1 + 1.)
        delta0 = 3. * val0 - p0; delta1 = 3. * val1 - p1

        if BACKWARD:
            h0 = carry0 + tl.load(grad + idx0)
            h1 = carry1 + tl.load(grad + idx1)
            u0 = h0 * g0 * (1. - val0 * val0)
            u1 = h1 * g1 * (1. - val1 * val1)
            ds = (tl.sum(u0 * v0, 0) + tl.sum(u1 * v1, 0)) * INV

            tl.store(dd + q0, h0 * delta0 * g0 * (1. - g0))
            tl.store(dd + q1, h1 * delta1 * g1 * (1. - g1))
            tl.store(dd + q0 + D, u0)
            tl.store(dd + q1 + D, u1)
            tl.store(dd + q0 + D * 2, ds * p0 * 1.5 * (1. - key0 * key0))
            tl.store(dd + q1 + D * 2, ds * p1 * 1.5 * (1. - key1 * key1))
            tl.store(dd + q0 + D * 3, u0 * s)
            tl.store(dd + q1 + D * 3, u1 * s)

            db0 = u0 * p1 * 1.5 * (1. - bth0 * bth0)
            db1 = u1 * p0 * 1.5 * (1. - bth1 * bth1)
            tl.store(dd + q0 + D * 4, db0)
            tl.store(dd + q1 + D * 4, db1)

            tl.store(de + idx0, u0 * a0 + db0 * be0)
            tl.store(de + idx1, u1 * a1 + db1 * be1)
            dw_a0 += u0 * emb0;   dw_a1 += u1 * emb1
            dw_be0 += db0 * emb0; dw_be1 += db1 * emb1
            dw0 += u0 * p0;       dw1 += u1 * p1

            carry0 = h0 * (1. - g0) + u0 * w0 + u1 * b1 + ds * k0
            carry1 = h1 * (1. - g1) + u1 * w1 + u0 * b0 + ds * k1
            dbase0 = tl.where(reset, dbase0 + carry0, dbase0)
            dbase1 = tl.where(reset, dbase1 + carry1, dbase1)
            carry0 = tl.where(reset, 0., carry0)
            carry1 = tl.where(reset, 0., carry1)
        else:
            p0 = p0 + g0 * delta0
            p1 = p1 + g1 * delta1
            tl.store(states + idx0, p0)
            tl.store(states + idx1, p1)

    if BACKWARD:
        tl.store(di + b * D + j0, carry0);  tl.store(di + b * D + j1, carry1)
        tl.store(dr + b * D + j0, dbase0);  tl.store(dr + b * D + j1, dbase1)
        tl.store(da + b * D + j0, dw_a0);   tl.store(da + b * D + j1, dw_a1)
        tl.store(dbe + b * D + j0, dw_be0); tl.store(dbe + b * D + j1, dw_be1)
        tl.store(df + b * D + j0, dw0);     tl.store(df + b * D + j1, dw1)


class PackedScanCrossBind(torch.autograd.Function):
    """v20 Pure O=1 Cross-Partner Holographic Binding Scan (homogeneous across all D coords!)."""
    @staticmethod
    def forward(ctx, drive, e, alpha, beta, feedback, initial, fresh, resets, warps):
        b, s, d = e.shape
        assert d % 128 == 0 and drive.shape == (b, s, 5 * d)
        assert alpha.numel() == beta.numel() == feedback.numel() == d
        assert initial.shape == fresh.shape == (b, d) and resets.shape == (b, s)
        args = [t.contiguous() for t in (drive, e, alpha, beta, feedback, initial, fresh, resets)]
        out = initial.new_empty(b, s, d)
        ctx.warps = max(1, int(warps))
        _scan_cross_bind[(d // 128, b)](
            *args, out, None, None, None, None, None, None, None, None,
            s, d, 64, 1 / math.sqrt(128), False, num_warps=ctx.warps,
        )
        ctx.save_for_backward(*args, out)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        drive, e, alpha, beta, feedback, initial, fresh, resets, out = ctx.saved_tensors
        b, s, d = e.shape
        dd, de = torch.empty_like(drive), torch.empty_like(e)
        da, dbe, df, di, dr = [torch.empty_like(initial) for _ in range(5)]
        _scan_cross_bind[(d // 128, b)](
            *ctx.saved_tensors, grad.contiguous(), dd, de, da, dbe, df, di, dr,
            s, d, 64, 1 / math.sqrt(128), True, num_warps=ctx.warps,
        )
        return (
            dd, de,
            da.sum(0).view_as(alpha), dbe.sum(0).view_as(beta),
            df.sum(0).view_as(feedback), di, dr, None, None,
        )


def reference_packed_cross_bind(drive, e, alpha, beta, feedback, initial, fresh, resets):
    """Exact PyTorch reference for PackedScanCrossBind (for CPU Gate 0A & gradient verification)."""
    b, s, d = e.shape
    n_tiles = d // 128
    inv = 1.0 / math.sqrt(128.0)
    rates, values, keys, res_vals, binds = drive.chunk(5, dim=-1)
    g_all = torch.sigmoid(rates.float())
    x_all = values.float() + alpha.float() * e.float()
    k_all = 1.5 * torch.tanh(keys.float())
    v_all = res_vals.float()
    b_all = 1.5 * torch.tanh(binds.float() + beta.float() * e.float())
    w = feedback.float()
    p = initial.float()
    fresh_f = fresh.float()
    outs = []
    for t in range(s):
        p = torch.where(resets[:, t, None], fresh_f, p)
        pt = p.view(b, n_tiles, 2, 64)
        p_swap = torch.flip(pt, dims=(2,)).reshape(b, d)
        s_t = (k_all[:, t].view(b, n_tiles, 128) * p.view(b, n_tiles, 128)).sum(dim=-1, keepdim=True) * inv
        res_t = (v_all[:, t].view(b, n_tiles, 128) * s_t).view(b, d)
        cand = 3.0 * torch.tanh((x_all[:, t] + w * p + b_all[:, t] * p_swap + res_t) / 3.0)
        p = p + g_all[:, t] * (cand - p)
        outs.append(p)
    return torch.stack(outs, dim=1)
