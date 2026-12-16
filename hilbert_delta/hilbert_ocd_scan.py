"""HilbertDelta v29: Orthogonal Corrective Delta (OCD) Scan (PyTorch Reference + Fused Triton).

Implements the three principles inside ONE indivisible 16K real vector Psi_t (ZERO extra state):
  1. Fast working scratchpad (p1, 64 floats/tile): pure bounded EMA + Fast-only tile resonance
     (ZERO Slow -> Fast feedback, making the coupled (Slow, Fast) Jacobian strictly block
      lower-triangular so spectral radius rho(J_full) = max(rho(J_SS), rho(J_FF))!).
  2. Slow long-term memory (p0, 64 floats/tile) partitioned into NG = 64 // M orthogonal
     subgroups of dimension M in {2, 16, 64}:
       a) Base coordinate update (small learned turnover g0 + optional Fast->Slow relativistic bind):
            pe0 = p0 + g0 * (3 * tanh((x0 + w0 * p0) / 3) - p0)
            p0_base = relativistic(pe0, db0)   [if USE_REL_BIND else pe0]
       b) Orthogonal Corrective Delta (rank-1 Householder/projection delta rule in R^M):
            Address (token-derived by default so "Martin->doctor" and "Megan->doctor" hit
            the SAME address; optional zero-init w_kf*p1 ablation when OCD_FAST_KEY=True):
              k_raw = keys0 + beta_k * emb0  [+ w_kf * p1]
              q_t   = k_raw / sqrt(||k_raw||_2^2 + eps_norm)      (unit vector in R^M)
            Target value (token + Fast scratchpad extraction):
              a_fast = <v0, p1> / sqrt(M)
              a_t    = 3 * tanh((a_tok + a_fast) / 3)             (bounded in (-3, 3))
            Innovation (what memory currently gets wrong along q_t):
              a_hat  = <q_t, p0_base>
              eps_t  = a_t - a_hat
            Exact orthogonal rank-1 correction (leaves all M-1 orthogonal dims 100% untouched!):
              eta_t  = sigmoid(eta_raw + eta_bias + d_eta_ctrl)
              p0_new = p0_base + eta_t * eps_t * q_t

Astra verification notes incorporated:
  - Address (q_t) is separated from Value (a_t) by default to prevent orthogonal address drift
    on reassignment ("Martin->doctor" vs "Megan->doctor").
  - Bounded scalar target |a_t| < 3 does NOT guarantee |p0_new| <= 3 under arbitrary orthogonal
    sequences; we expose an optional line-segment box guard (bound=3.0) in the reference path
    and log max(|Psi|), RMS, |eps|, eta, and |a_hat| in training/eval telemetry.
  - All Triton row offsets use tl.int64 to prevent int32 overflow on large B * S * DRIVE_STRIDE.
"""
from __future__ import annotations

import math
import torch
try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    libdevice = None
    HAS_TRITON = False


def _triton_jit(fn):
    return triton.jit(fn) if HAS_TRITON else fn


@_triton_jit
def _scan_ocd(
    drive, e, ocd_in, ctrl4, alpha, beta_s, abias_s, beta_k, eta_bias, w_kf, f,
    initial, fresh, resets, states, grad,
    dd, de, docd, dctrl, da, dbe_s, dab_s, dbk, detab, dwkf, df, di, dr,
    S: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr,
    M: tl.constexpr, NG: tl.constexpr, INV_SQRT_M: tl.constexpr, INV_FAST: tl.constexpr,
    NTILES: tl.constexpr, USE_REL_BIND: tl.constexpr, USE_FAST_KEY: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    b = tl.program_id(1)
    tile_id = tl.program_id(0)
    tile_base = tile_id * (2 * HALF)

    # 2D register tile (NG, M) covering all 64 Slow / 64 Fast coordinates in this tile
    jg = tl.arange(0, NG)
    jm = tl.arange(0, M)
    off = jg[:, None] * M + jm[None, :]          # [NG, M] in 0..63
    j0 = tile_base + off                         # Slow coords in 0..D-1
    j1 = tile_base + HALF + off                  # Fast coords in 0..D-1
    js = tile_id * HALF + off                    # Compact [D//2] index
    gidx = tile_id * NG + jg                     # Group index in 0..(NTILES*NG - 1)
    NG_TOT: tl.constexpr = NTILES * NG
    DRIVE_STRIDE: tl.constexpr = 4 * D + (D // 2)

    a0 = tl.load(alpha + j0);       a1 = tl.load(alpha + j1)
    w0 = tl.load(f + j0);           w1 = tl.load(f + j1)
    bk0 = tl.load(beta_k + js)
    eb_g = tl.load(eta_bias + gidx)
    if USE_REL_BIND:
        be0 = tl.load(beta_s + js)
        ab0 = tl.load(abias_s + js)
    if USE_FAST_KEY:
        wkf0 = tl.load(w_kf + js)

    start0 = tl.load(initial + b * D + j0); start1 = tl.load(initial + b * D + j1)
    base0 = tl.load(fresh + b * D + j0);    base1 = tl.load(fresh + b * D + j1)
    p0 = start0; p1 = start1

    carry0 = tl.full((NG, M), 0., tl.float32); carry1 = tl.full((NG, M), 0., tl.float32)
    dw0 = tl.full((NG, M), 0., tl.float32);    dw1 = tl.full((NG, M), 0., tl.float32)
    dw_a0 = tl.full((NG, M), 0., tl.float32);  dw_a1 = tl.full((NG, M), 0., tl.float32)
    dw_bk0 = tl.full((NG, M), 0., tl.float32)
    dw_etab = tl.full((NG,), 0., tl.float32)
    dw_be0 = tl.full((NG, M), 0., tl.float32)
    dw_ab0 = tl.full((NG, M), 0., tl.float32)
    dw_wkf0 = tl.full((NG, M), 0., tl.float32)
    dbase0 = tl.full((NG, M), 0., tl.float32); dbase1 = tl.full((NG, M), 0., tl.float32)

    for it in range(S):
        t = S - it - 1 if BACKWARD else it
        row = (b * S + t).to(tl.int64)
        idx0 = row * D + j0;     idx1 = row * D + j1
        qbase = row * DRIVE_STRIDE
        q0 = qbase + j0;         q1 = qbase + j1
        qb0 = qbase + 4 * D + js
        obase = row * (2 * NG_TOT)
        oa_idx = obase + gidx
        oe_idx = obase + NG_TOT + gidx
        cbase = row * 4

        if BACKWARD:
            p0 = tl.where(t > 0, tl.load(states + idx0 - D, t > 0, 0.), start0)
            p1 = tl.where(t > 0, tl.load(states + idx1 - D, t > 0, 0.), start1)
        reset = tl.load(resets + row) != 0
        p0 = tl.where(reset, base0, p0)
        p1 = tl.where(reset, base1, p1)

        dg0 = tl.load(ctrl4 + cbase + 0).to(tl.float32)
        dg1 = tl.load(ctrl4 + cbase + 1).to(tl.float32)
        da0 = tl.load(ctrl4 + cbase + 2).to(tl.float32)
        deta = tl.load(ctrl4 + cbase + 3).to(tl.float32)

        emb0 = tl.load(e + idx0).to(tl.float32); emb1 = tl.load(e + idx1).to(tl.float32)
        g0 = tl.sigmoid(tl.load(drive + q0).to(tl.float32) + dg0)
        g1 = tl.sigmoid(tl.load(drive + q1).to(tl.float32) + dg1)
        x0 = tl.load(drive + q0 + D).to(tl.float32) + a0 * emb0
        x1 = tl.load(drive + q1 + D).to(tl.float32) + a1 * emb1

        # Slow raw key for OCD address; Fast key for Fast-only tile resonance
        k0_drv = tl.load(drive + q0 + D * 2).to(tl.float32)
        key1 = libdevice.tanh(tl.load(drive + q1 + D * 2).to(tl.float32)); k1 = 1.5 * key1
        v0 = tl.load(drive + q0 + D * 3).to(tl.float32)
        v1 = tl.load(drive + q1 + D * 3).to(tl.float32)

        # 1. Fast half: pure bounded EMA + Fast-only resonance (ZERO Slow -> Fast path!)
        s1 = tl.sum(k1 * p1) * INV_FAST
        z1 = (x1 + w1 * p1 + v1 * s1) * (1. / 3.)
        exp1 = tl.exp(tl.minimum(tl.maximum(2. * z1, -12.), 12.)); val1 = (exp1 - 1.) / (exp1 + 1.)
        dema1 = 3. * val1 - p1
        p1_new = p1 + g1 * dema1

        # 2. Slow base coordinate update (tiny learned turnover + optional Fast->Slow relativistic bind)
        z0 = (x0 + w0 * p0) * (1. / 3.)
        exp0 = tl.exp(tl.minimum(tl.maximum(2. * z0, -12.), 12.)); val0 = (exp0 - 1.) / (exp0 + 1.)
        dema0 = 3. * val0 - p0
        pe0 = p0 + g0 * dema0

        if USE_REL_BIND:
            bth0 = libdevice.tanh(tl.load(drive + qb0).to(tl.float32) + be0 * emb0)
            b0 = 1.5 * bth0
            siga0 = tl.sigmoid(ab0 + da0)
            add0 = 0.5 * siga0
            zb0 = (add0 * b0 * p1) * (1. / 3.)
            eb0 = tl.exp(tl.minimum(tl.maximum(2. * zb0, -12.), 12.)); vb0 = (eb0 - 1.) / (eb0 + 1.)
            db0 = 3. * vb0
            inv_den0 = 1. / (1. + (pe0 * db0) * (1. / 9.))
            p0_base = (pe0 + db0) * inv_den0
        else:
            p0_base = pe0

        # 3. Orthogonal Corrective Delta (OCD) on Slow [NG, M] subgroups!
        if USE_FAST_KEY:
            k_raw = k0_drv + bk0 * emb0 + wkf0 * p1
        else:
            k_raw = k0_drv + bk0 * emb0
        kn2 = tl.sum(k_raw * k_raw, axis=1)[:, None] + 1e-6
        inv_kn = tl.rsqrt(kn2)
        q_unit = k_raw * inv_kn                                   # [NG, M], ||q||_2 = 1

        a_tok = tl.load(ocd_in + oa_idx).to(tl.float32)           # [NG]
        eta_raw = tl.load(ocd_in + oe_idx).to(tl.float32)         # [NG]
        eta = tl.sigmoid(eta_raw + eb_g + deta)                   # [NG] in (0, 1)

        a_fast = tl.sum(v0 * p1, axis=1) * INV_SQRT_M             # [NG]
        za = (a_tok + a_fast) * (1. / 3.)
        ea = tl.exp(tl.minimum(tl.maximum(2. * za, -12.), 12.))
        va = (ea - 1.) / (ea + 1.)
        a_tgt = 3. * va                                           # [NG] in (-3, 3)

        a_hat = tl.sum(q_unit * p0_base, axis=1)                  # [NG]
        eps = a_tgt - a_hat                                       # [NG]
        p0_new = p0_base + (eta * eps)[:, None] * q_unit          # [NG, M]

        if BACKWARD:
            h0 = carry0 + tl.load(grad + idx0)
            h1 = carry1 + tl.load(grad + idx1)

            # --- Backward through Step 3: OCD p0_new = p0_base + (eta * eps)[:, None] * q_unit ---
            hq = tl.sum(h0 * q_unit, axis=1)                      # [NG]
            h_p0_base = h0 - (eta * hq)[:, None] * q_unit         # (I - eta q q^T) h0  [NG, M]

            d_eta_raw = hq * eps * eta * (1. - eta)               # [NG]
            d_za = (hq * eta) * (1. - va * va)                    # [NG]
            tl.store(docd + oa_idx, d_za)
            tl.store(docd + oe_idx, d_eta_raw)
            dw_etab += d_eta_raw

            d_v0 = (d_za * INV_SQRT_M)[:, None] * p1              # [NG, M]
            dp1_ocd = (d_za * INV_SQRT_M)[:, None] * v0           # [NG, M]

            # d_q = (eta * eps) * h0 - (eta * hq) * p0_base
            d_q = (eta * eps)[:, None] * h0 - (eta * hq)[:, None] * p0_base
            dq_dot_q = tl.sum(d_q * q_unit, axis=1)[:, None]
            d_k_raw = inv_kn * (d_q - dq_dot_q * q_unit)          # [NG, M]

            tl.store(dd + q0 + D * 2, d_k_raw)
            tl.store(dd + q0 + D * 3, d_v0)
            dw_bk0 += d_k_raw * emb0
            if USE_FAST_KEY:
                dw_wkf0 += d_k_raw * p1
                dp1_ocd = dp1_ocd + d_k_raw * wkf0

            # --- Backward through Step 2: Slow base + optional Fast->Slow relativistic bind ---
            if USE_REL_BIND:
                id0_sq = inv_den0 * inv_den0
                h_pe0 = h_p0_base * (1. - db0 * db0 * (1. / 9.)) * id0_sq
                h_db0 = h_p0_base * (1. - pe0 * pe0 * (1. / 9.)) * id0_sq
                ub0 = h_db0 * (1. - vb0 * vb0)
                db_raw0 = ub0 * add0 * p1 * 1.5 * (1. - bth0 * bth0)
                tl.store(dd + qb0, db_raw0)
                dab_t0 = ub0 * b0 * p1 * add0 * (1. - siga0)
                dw_ab0 += dab_t0
                dw_be0 += db_raw0 * emb0
                dp1_rel = ub0 * add0 * b0
                de_rel = db_raw0 * be0
                dc_da0 = tl.sum(dab_t0)
            else:
                h_pe0 = h_p0_base
                tl.store(dd + qb0, tl.full((NG, M), 0., tl.float32))
                dp1_rel = tl.full((NG, M), 0., tl.float32)
                de_rel = tl.full((NG, M), 0., tl.float32)
                dc_da0 = 0.0

            u0 = h_pe0 * g0 * (1. - val0 * val0)
            dd_g0 = h_pe0 * dema0 * g0 * (1. - g0)
            tl.store(dd + q0, dd_g0)
            tl.store(dd + q0 + D, u0)

            # --- Backward through Step 1: Fast EMA + Fast-only resonance ---
            u1 = h1 * g1 * (1. - val1 * val1)
            ds1 = tl.sum(u1 * v1) * INV_FAST
            dd_g1 = h1 * dema1 * g1 * (1. - g1)
            tl.store(dd + q1, dd_g1)
            tl.store(dd + q1 + D, u1)
            tl.store(dd + q1 + D * 2, ds1 * p1 * 1.5 * (1. - key1 * key1))
            tl.store(dd + q1 + D * 3, u1 * s1)

            dc_base = (row * NTILES + tile_id) * 4
            tl.store(dctrl + dc_base + 0, tl.sum(dd_g0))
            tl.store(dctrl + dc_base + 1, tl.sum(dd_g1))
            tl.store(dctrl + dc_base + 2, dc_da0)
            tl.store(dctrl + dc_base + 3, tl.sum(d_eta_raw))

            tl.store(de + idx0, u0 * a0 + d_k_raw * bk0 + de_rel)
            tl.store(de + idx1, u1 * a1)
            dw_a0 += u0 * emb0; dw_a1 += u1 * emb1
            dw0 += u0 * p0;     dw1 += u1 * p1

            # Block lower-triangular recurrent carry: Slow NEVER feeds back into Fast!
            carry0 = h_pe0 * (1. - g0) + u0 * w0
            carry1 = h1 * (1. - g1) + u1 * w1 + ds1 * k1 + dp1_rel + dp1_ocd
            dbase0 = tl.where(reset, dbase0 + carry0, dbase0)
            dbase1 = tl.where(reset, dbase1 + carry1, dbase1)
            carry0 = tl.where(reset, 0., carry0)
            carry1 = tl.where(reset, 0., carry1)
        else:
            p0 = p0_new; p1 = p1_new
            tl.store(states + idx0, p0)
            tl.store(states + idx1, p1)

    if BACKWARD:
        tl.store(di + b * D + j0, carry0);  tl.store(di + b * D + j1, carry1)
        tl.store(dr + b * D + j0, dbase0);  tl.store(dr + b * D + j1, dbase1)
        tl.store(da + b * D + j0, dw_a0);   tl.store(da + b * D + j1, dw_a1)
        tl.store(dbk + b * (D // 2) + js, dw_bk0)
        tl.store(detab + b * NG_TOT + gidx, dw_etab)
        tl.store(df + b * D + j0, dw0);     tl.store(df + b * D + j1, dw1)
        if USE_REL_BIND:
            tl.store(dbe_s + b * (D // 2) + js, dw_be0)
            tl.store(dab_s + b * (D // 2) + js, dw_ab0)
        if USE_FAST_KEY:
            tl.store(dwkf + b * (D // 2) + js, dw_wkf0)


class PackedScanOCD(torch.autograd.Function):
    """v29 Pure O=1 Orthogonal Corrective Delta (OCD) Fused Triton Scan."""
    @staticmethod
    def forward(
        ctx, drive, e, ocd_in, ctrl4, alpha, beta_s, abias_s, beta_k, eta_bias, w_kf,
        feedback, initial, fresh, resets, group_dim, use_rel_bind, use_fast_key, warps,
    ):
        b, s, d = e.shape
        m = int(group_dim)
        assert d % 128 == 0 and m in (2, 16, 64)
        ntiles = d // 128
        ng = 64 // m
        ng_tot = ntiles * ng
        assert drive.shape == (b, s, 4 * d + d // 2)
        assert ocd_in.shape == (b, s, 2 * ng_tot)
        assert ctrl4.shape == (b, s, 4)
        assert alpha.numel() == feedback.numel() == d
        assert beta_s.numel() == abias_s.numel() == beta_k.numel() == w_kf.numel() == d // 2
        assert eta_bias.numel() == ng_tot

        args = [
            t.contiguous()
            for t in (drive, e, ocd_in, ctrl4, alpha, beta_s, abias_s, beta_k, eta_bias, w_kf, feedback, initial, fresh, resets)
        ]
        out = initial.new_empty(b, s, d)
        ctx.warps = max(1, int(warps))
        ctx.group_dim = m
        ctx.use_rel_bind = bool(use_rel_bind)
        ctx.use_fast_key = bool(use_fast_key)
        _scan_ocd[(ntiles, b)](
            *args, out, None,
            None, None, None, None, None, None, None, None, None, None, None, None, None,
            s, d, 64, m, ng, 1.0 / math.sqrt(float(m)), 1.0 / math.sqrt(64.0),
            ntiles, ctx.use_rel_bind, ctx.use_fast_key, False, num_warps=ctx.warps,
        )
        ctx.save_for_backward(*args, out)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        (
            drive, e, ocd_in, ctrl4, alpha, beta_s, abias_s, beta_k, eta_bias, w_kf,
            feedback, initial, fresh, resets, out,
        ) = ctx.saved_tensors
        b, s, d = e.shape
        m = ctx.group_dim
        ntiles = d // 128
        ng = 64 // m
        ng_tot = ntiles * ng

        dd = torch.empty_like(drive)
        de = torch.empty_like(e)
        docd = torch.empty_like(ocd_in)
        dctrl = initial.new_empty(b, s, ntiles, 4)
        da, df, di, dr = [torch.empty_like(initial) for _ in range(4)]
        dbe_s = initial.new_zeros(b, d // 2)
        dab_s = initial.new_zeros(b, d // 2)
        dbk = initial.new_empty(b, d // 2)
        detab = initial.new_empty(b, ng_tot)
        dwkf = initial.new_zeros(b, d // 2)

        _scan_ocd[(ntiles, b)](
            *ctx.saved_tensors, grad.contiguous(),
            dd, de, docd, dctrl, da, dbe_s, dab_s, dbk, detab, dwkf, df, di, dr,
            s, d, 64, m, ng, 1.0 / math.sqrt(float(m)), 1.0 / math.sqrt(64.0),
            ntiles, ctx.use_rel_bind, ctx.use_fast_key, True, num_warps=ctx.warps,
        )
        return (
            dd, de, docd, dctrl.sum(dim=2).to(ctrl4.dtype),
            da.sum(0).view_as(alpha),
            dbe_s.sum(0).view_as(beta_s) if ctx.use_rel_bind else torch.zeros_like(beta_s),
            dab_s.sum(0).view_as(abias_s) if ctx.use_rel_bind else torch.zeros_like(abias_s),
            dbk.sum(0).view_as(beta_k),
            detab.sum(0).view_as(eta_bias),
            dwkf.sum(0).view_as(w_kf) if ctx.use_fast_key else torch.zeros_like(w_kf),
            df.sum(0).view_as(feedback),
            di, dr, None, None, None, None, None,
        )


def _feasible_box_step(p0_base: torch.Tensor, q: torch.Tensor, a_tgt: torch.Tensor, eta: torch.Tensor, bound: float = 3.0) -> torch.Tensor:
    """Astra's line-segment feasible box guard preserving exact orthogonality & |p| <= bound."""
    a_hat = (q * p0_base).sum(dim=-1, keepdim=True)
    eps = a_tgt.unsqueeze(-1) - a_hat
    v = torch.sign(eps) * q
    slack = (bound - torch.sign(v) * p0_base).clamp(min=0.0)
    safe = torch.where(v == 0, torch.ones_like(v), v.abs())
    room = torch.where(v == 0, torch.full_like(v, float("inf")), slack / safe).amin(dim=-1, keepdim=True)
    step = torch.minimum(eps.abs(), room)
    return p0_base + eta.unsqueeze(-1) * step * v


def reference_packed_ocd(
    drive, e, ocd_in, ctrl4, alpha, beta_s, abias_s, beta_k, eta_bias, w_kf,
    feedback, initial, fresh, resets, group_dim: int = 16,
    use_rel_bind: bool = True, use_fast_key: bool = False,
    box_guard: bool = False, return_stats: bool = False,
):
    """Exact PyTorch reference for PackedScanOCD (FP32/FP64 verification, Gate 0A & telemetry)."""
    b, s, d = e.shape
    m = int(group_dim)
    assert d % 128 == 0 and m in (2, 16, 64)
    nt = d // 128
    ng = 64 // m
    ng_tot = nt * ng
    inv_sqrt_m = 1.0 / math.sqrt(float(m))
    inv_fast = 1.0 / math.sqrt(64.0)
    fdt = initial.dtype if initial.dtype == torch.float64 else torch.float32

    rates = drive[..., :d].to(fdt).view(b, s, nt, 2, ng, m)
    values = drive[..., d:2 * d].to(fdt).view(b, s, nt, 2, ng, m)
    keys = drive[..., 2 * d:3 * d].to(fdt).view(b, s, nt, 2, ng, m)
    res_vals = drive[..., 3 * d:4 * d].to(fdt).view(b, s, nt, 2, ng, m)
    binds_s = drive[..., 4 * d:].to(fdt).view(b, s, nt, ng, m)

    e_v = e.to(fdt).view(b, s, nt, 2, ng, m)
    e0 = e_v[:, :, :, 0]
    e1 = e_v[:, :, :, 1]

    a_tok_all = ocd_in[..., :ng_tot].to(fdt).view(b, s, nt, ng)
    eta_raw_all = ocd_in[..., ng_tot:].to(fdt).view(b, s, nt, ng)
    c4 = ctrl4.to(fdt)

    g0_all = torch.sigmoid(rates[:, :, :, 0] + c4[:, :, 0].view(b, s, 1, 1, 1))
    g1_all = torch.sigmoid(rates[:, :, :, 1] + c4[:, :, 1].view(b, s, 1, 1, 1))
    eta_all = torch.sigmoid(
        eta_raw_all + eta_bias.to(fdt).view(1, 1, nt, ng) + c4[:, :, 3].view(b, s, 1, 1)
    )

    a_v = alpha.to(fdt).view(1, 1, nt, 2, ng, m)
    x0_all = values[:, :, :, 0] + a_v[:, :, :, 0] * e0
    x1_all = values[:, :, :, 1] + a_v[:, :, :, 1] * e1

    k0_drv_all = keys[:, :, :, 0]
    k1_all = 1.5 * torch.tanh(keys[:, :, :, 1])
    v0_all = res_vals[:, :, :, 0]
    v1_all = res_vals[:, :, :, 1]

    bk = beta_k.to(fdt).view(1, nt, ng, m)
    wkf = w_kf.to(fdt).view(1, nt, ng, m)
    w_v = feedback.to(fdt).view(1, nt, 2, ng, m)
    w0 = w_v[:, :, 0]
    w1 = w_v[:, :, 1]

    if use_rel_bind:
        be_s = beta_s.to(fdt).view(1, 1, nt, ng, m)
        ab_s = abias_s.to(fdt).view(1, 1, nt, ng, m)
        b0_all = 1.5 * torch.tanh(binds_s + be_s * e0)
        add0_all = 0.5 * torch.sigmoid(ab_s + c4[:, :, 2].view(b, s, 1, 1, 1))

    p = initial.to(fdt).view(b, nt, 2, ng, m)
    p0 = p[:, :, 0]
    p1 = p[:, :, 1]
    fr = fresh.to(fdt).view(b, nt, 2, ng, m)
    fr0, fr1 = fr[:, :, 0], fr[:, :, 1]

    outs = []
    eps_abs_sum = 0.0
    ahat_abs_sum = 0.0
    eta_sum = 0.0
    for t in range(s):
        r_m = resets[:, t].view(b, 1, 1, 1)
        p0 = torch.where(r_m, fr0, p0)
        p1 = torch.where(r_m, fr1, p1)

        # 1. Fast half (Fast-only resonance)
        s1 = (k1_all[:, t] * p1).sum(dim=(-2, -1), keepdim=True) * inv_fast
        z1 = ((x1_all[:, t] + w1 * p1 + v1_all[:, t] * s1) / 3.0).clamp(-6.0, 6.0)
        p1_new = p1 + g1_all[:, t] * (3.0 * torch.tanh(z1) - p1)

        # 2. Slow base
        z0 = ((x0_all[:, t] + w0 * p0) / 3.0).clamp(-6.0, 6.0)
        pe0 = p0 + g0_all[:, t] * (3.0 * torch.tanh(z0) - p0)
        if use_rel_bind:
            zb0 = ((add0_all[:, t] * b0_all[:, t] * p1) / 3.0).clamp(-6.0, 6.0)
            db0 = 3.0 * torch.tanh(zb0)
            p0_base = (pe0 + db0) / (1.0 + (pe0 * db0) / 9.0)
        else:
            p0_base = pe0

        # 3. OCD on Slow [b, nt, ng, m]
        k_raw = k0_drv_all[:, t] + bk * e0[:, t]
        if use_fast_key:
            k_raw = k_raw + wkf * p1
        q_unit = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)
        a_fast = (v0_all[:, t] * p1).sum(dim=-1) * inv_sqrt_m
        za = ((a_tok_all[:, t] + a_fast) / 3.0).clamp(-6.0, 6.0)
        a_tgt = 3.0 * torch.tanh(za)
        a_hat = (q_unit * p0_base).sum(dim=-1)
        eps = a_tgt - a_hat
        eta_t = eta_all[:, t]
        if box_guard:
            p0_new = _feasible_box_step(p0_base, q_unit, a_tgt, eta_t, bound=3.0)
        else:
            p0_new = p0_base + (eta_t * eps).unsqueeze(-1) * q_unit

        if return_stats:
            eps_abs_sum = eps_abs_sum + float(eps.detach().abs().mean().item())
            ahat_abs_sum = ahat_abs_sum + float(a_hat.detach().abs().mean().item())
            eta_sum = eta_sum + float(eta_t.detach().mean().item())

        p0, p1 = p0_new, p1_new
        outs.append(torch.stack([p0, p1], dim=2).reshape(b, d))

    states = torch.stack(outs, dim=1)
    if return_stats:
        stats = {
            "ocd_eps_abs_mean": eps_abs_sum / max(1, s),
            "ocd_ahat_abs_mean": ahat_abs_sum / max(1, s),
            "ocd_eta_mean": eta_sum / max(1, s),
            "max_abs_psi": float(states.detach().abs().max().item()),
            "rms_psi": float(states.detach().pow(2).mean().sqrt().item()),
        }
        return states, stats
    return states
