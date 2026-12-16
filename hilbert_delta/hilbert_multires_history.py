"""HilbertDelta v27: Deterministic Multiresolution Positional History & Multiscale Velocity.

ZERO trainable compression matrices. ZERO extra memory outside the declared persistent state budget.
Preserves exact total recurrent state budget (e.g., v27-B: 12,288 position + 4,096 history = 16,384 floats
= 32.0 KiB BF16 / 64.0 KiB FP32).

Mathematical specification:
  - Fixed deterministic row-orthonormal compressors C_k (C_k @ C_k^T === I_{w_k}):
      C_k(x) = sum_{g=0..r_k-1} (sgn_{k,g} * x[perm_{k,g}]) / sqrt(r_k)
    * Preserves expected per-coordinate RMS, pairwise inner products, angles, and RMS distances!
    * Touches every coordinate with zero dropped coordinates and zero dense projection matrices.
  - Simultaneous lag-1 multiresolution history update (strictly consumes t-1 states, NO same-token cascade!):
      H_t^(1) = C_1(X_{t-1})
      H_t^(k) = (1 - alpha_k) * H_{t-1}^(k) + alpha_k * C_k(H_{t-1}^(k-1))   for k = 2 .. L
    * Default schedule (Wybren & Codex): alpha_1 = 1.0, alpha_k = 2^(2-k) for k >= 2
      -> Exact mean impulse delays [1, 2, 4, 8, 16, 32, 64, 128, 256, 512] tokens!
    * Pure cascade control (v27-C): alpha_k = 1.0 for all k -> delays [1, 2, 3, ..., 10] tokens.
  - Derived multiscale displacement / velocity (computed on the fly, discarded after use):
      Z_t^(k) = P_k(X_t) = C_k(C_{k-1}(...C_1(X_t)))
      V_t^(k) = Z_t^(k) - H_t^(k)
  - Exact fixed point at document start / reset:
      X_{-1} = psi0, H_{-1}^(k) = P_k(psi0)  =>  on reset, H_t^(k) === P_k(psi0) and V_0^(k) = P_k(X_0 - psi0).
"""
from __future__ import annotations

import math
import torch
from torch import nn

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


PRESETS = {
    # v27-B (preferred): 12,288 pos + 4,096 hist = 16,384 total
    "v27b": (12288, (2048, 1024, 512, 256, 128, 64, 32, 16, 8, 8)),
    # v27-A (equal split): 8,192 pos + 8,192 hist = 16,384 total
    "v27a": (8192, (4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 16)),
    # v27-D (wider levels): 12,288 pos + 4,096 hist = 16,384 total (fewer, wider levels)
    "v27d": (12288, (2048, 1024, 512, 256, 256)),
}


def default_alphas(n_levels: int, pure_cascade: bool = False) -> tuple[float, ...]:
    """Temporal integration schedule: alpha[1]=1.0, alpha[k]=2^(2-k) for k=2..L."""
    if pure_cascade:
        return tuple(1.0 for _ in range(n_levels))
    return tuple(1.0 if k == 1 else float(2.0 ** (2 - k)) for k in range(1, n_levels + 1))


if _HAS_TRITON:
    @triton.jit
    def _linear_ema_kernel(
        u_ptr, init_ptr, fresh_ptr, reset_ptr, out_ptr, grad_ptr,
        du_ptr, di_ptr, df_ptr,
        S: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr,
        ALPHA: tl.constexpr, BACKWARD: tl.constexpr,
    ):
        b = tl.program_id(1)
        j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = j < W
        start = tl.load(init_ptr + b * W + j, mask=mask, other=0.0).to(tl.float32)
        fresh = tl.load(fresh_ptr + b * W + j, mask=mask, other=0.0).to(tl.float32)
        one_m_a = 1.0 - ALPHA
        if BACKWARD:
            carry = tl.zeros((BLOCK,), dtype=tl.float32)
            dfresh = tl.zeros((BLOCK,), dtype=tl.float32)
            for it in range(S):
                t = S - 1 - it
                row = b * S + t
                idx = row * W + j
                rst = tl.load(reset_ptr + row) != 0
                gh = carry + tl.load(grad_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                tl.store(du_ptr + idx, ALPHA * gh, mask=mask)
                gprev = one_m_a * gh
                dfresh = tl.where(rst, dfresh + gprev, dfresh)
                carry = tl.where(rst, 0.0, gprev)
            tl.store(di_ptr + b * W + j, carry, mask=mask)
            tl.store(df_ptr + b * W + j, dfresh, mask=mask)
        else:
            h = start
            for t in range(S):
                row = b * S + t
                idx = row * W + j
                rst = tl.load(reset_ptr + row) != 0
                h = tl.where(rst, fresh, h)
                ut = tl.load(u_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                h = one_m_a * h + ALPHA * ut
                tl.store(out_ptr + idx, h, mask=mask)


class LinearEMAScan(torch.autograd.Function):
    """Fused FP32 Triton 1D linear EMA scan with exact doc-reset & analytic backward."""

    @staticmethod
    def forward(ctx, u, h_init, h_fresh, resets, alpha: float):
        B, S, W = u.shape
        u_c = u.float().contiguous()
        hi_c = h_init.float().contiguous()
        hf_c = h_fresh.float().contiguous()
        rst_c = resets.contiguous()
        out = u_c.new_empty(B, S, W)
        block = min(128, triton.next_power_of_2(W))
        grid = (triton.cdiv(W, block), B)
        _linear_ema_kernel[grid](
            u_c, hi_c, hf_c, rst_c, out, None, None, None, None,
            S, W, block, float(alpha), False, num_warps=2 if block >= 64 else 1,
        )
        ctx.save_for_backward(hi_c, hf_c, rst_c)
        ctx.alpha = float(alpha)
        ctx.W = W
        ctx.block = block
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        hi_c, hf_c, rst_c = ctx.saved_tensors
        B, S, W = grad_out.shape
        g_c = grad_out.float().contiguous()
        du = g_c.new_empty(B, S, W)
        di = hi_c.new_empty(B, W)
        df = hf_c.new_empty(B, W)
        block = ctx.block
        grid = (triton.cdiv(W, block), B)
        _linear_ema_kernel[grid](
            None, hi_c, hf_c, rst_c, None, g_c, du, di, df,
            S, W, block, ctx.alpha, True, num_warps=2 if block >= 64 else 1,
        )
        return du, di, df, None, None


def reference_linear_ema(u: torch.Tensor, h_init: torch.Tensor, h_fresh: torch.Tensor, resets: torch.Tensor, alpha: float) -> torch.Tensor:
    """Exact PyTorch reference for 1D linear EMA with doc reset."""
    B, S, W = u.shape
    h = h_init.float()
    hf = h_fresh.float()
    uf = u.float()
    one_m_a = 1.0 - float(alpha)
    outs = []
    for t in range(S):
        h = torch.where(resets[:, t, None], hf, h)
        h = one_m_a * h + float(alpha) * uf[:, t]
        outs.append(h)
    return torch.stack(outs, dim=1)


class MultiresHistory(nn.Module):
    """Deterministic Multiresolution Positional History & Multiscale Velocity Engine (0 trainable params!)."""

    def __init__(
        self,
        d_pos: int = 12288,
        widths: tuple[int, ...] = (2048, 1024, 512, 256, 128, 64, 32, 16, 8, 8),
        alphas: tuple[float, ...] | None = None,
        pure_cascade: bool = False,
        seed: int = 27001,
    ):
        super().__init__()
        self.d_pos = int(d_pos)
        self.widths = tuple(int(w) for w in widths)
        self.n_levels = len(self.widths)
        self.d_hist = sum(self.widths)
        self.d_total = self.d_pos + self.d_hist
        self.alphas = tuple(alphas) if alphas is not None else default_alphas(self.n_levels, pure_cascade=pure_cascade)
        assert len(self.alphas) == self.n_levels

        # Level offsets inside the flat [D_hist] tensor
        offs = [0]
        for w in self.widths:
            offs.append(offs[-1] + w)
        self.offsets = tuple(offs)

        # Deterministic seeded signed permutations for row-orthonormal C_k (C_k @ C_k^T === I)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        prev_w = self.d_pos
        ratios = []
        for k, out_w in enumerate(self.widths):
            assert prev_w % out_w == 0, f"Level {k+1}: prev width {prev_w} must be divisible by {out_w}"
            r = prev_w // out_w
            ratios.append(r)
            perm = torch.randperm(prev_w, generator=gen, dtype=torch.long)
            sgn = (torch.randint(0, 2, (prev_w,), generator=gen, dtype=torch.int8) * 2 - 1).float() / math.sqrt(float(r))
            self.register_buffer(f"perm_{k}", perm)
            self.register_buffer(f"sgn_{k}", sgn)
            prev_w = out_w
        self.ratios = tuple(ratios)

    def compress_step(self, x: torch.Tensor, level_idx: int) -> torch.Tensor:
        """Apply exact deterministic row-orthonormal C_{level_idx+1}: [..., in_w] -> [..., out_w]."""
        perm = getattr(self, f"perm_{level_idx}")
        sgn = getattr(self, f"sgn_{level_idx}")
        out_w = self.widths[level_idx]
        r = self.ratios[level_idx]
        y = x.index_select(-1, perm) * sgn.to(x.dtype)
        if r == 1:
            return y
        return y.reshape(*x.shape[:-1], out_w, r).sum(dim=-1)

    def project_all(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Compute composed projections Z^(k) = P_k(x) = C_k(...C_1(x)) for all k = 1..L."""
        zs = []
        cur = x.float()
        for k in range(self.n_levels):
            cur = self.compress_step(cur, k)
            zs.append(cur)
        return zs

    def init_history(self, psi0_pos: torch.Tensor) -> torch.Tensor:
        """Exact equilibrium history at doc start: H_{-1}^(k) = P_k(psi0_pos) -> [B, D_hist]."""
        return torch.cat(self.project_all(psi0_pos), dim=-1)

    def split_history(self, h_flat: torch.Tensor) -> list[torch.Tensor]:
        return [h_flat[..., self.offsets[k]:self.offsets[k + 1]] for k in range(self.n_levels)]

    def forward_reference(
        self,
        x_seq: torch.Tensor,
        x_init: torch.Tensor,
        h_init_flat: torch.Tensor,
        psi0_pos: torch.Tensor,
        resets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact step-by-step PyTorch reference (simultaneous lag-1 updates, zero same-token cascade!).

        Returns:
            h_all: [B, S, D_hist] FP32 historical positions H_t^(1..L)
            v_all: [B, S, D_hist] FP32 derived multiscale velocities V_t^(1..L) = P_k(X_t) - H_t^(k)
            z_all: [B, S, D_hist] FP32 current projections Z_t^(1..L) = P_k(X_t)
        """
        B, S, _ = x_seq.shape
        x_f = x_seq.float()
        x_prev = x_init.float()
        h_prev = [t.float() for t in self.split_history(h_init_flat)]
        h_fresh = self.project_all(psi0_pos.float())
        x_fresh = psi0_pos.float()

        h_steps = []
        for t in range(S):
            rst = resets[:, t, None]
            xp = torch.where(rst, x_fresh, x_prev)
            hp = [torch.where(rst, h_fresh[k], h_prev[k]) for k in range(self.n_levels)]

            # Simultaneous update: EVERY level consumes ONLY t-1 representations!
            h_new = []
            for k in range(self.n_levels):
                src = xp if k == 0 else hp[k - 1]
                comp = self.compress_step(src, k)
                ak = self.alphas[k]
                if ak == 1.0:
                    h_new.append(comp)
                else:
                    h_new.append((1.0 - ak) * hp[k] + ak * comp)

            h_steps.append(torch.cat(h_new, dim=-1))
            x_prev = x_f[:, t]
            h_prev = h_new

        h_all = torch.stack(h_steps, dim=1)
        z_all = torch.cat(self.project_all(x_f), dim=-1)
        v_all = z_all - h_all
        return h_all, v_all, z_all

    def forward(
        self,
        x_seq: torch.Tensor,
        x_init: torch.Tensor,
        h_init_flat: torch.Tensor,
        psi0_pos: torch.Tensor,
        resets: torch.Tensor,
        use_triton: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast GPU multiresolution cascade (exact parallel compressions + fused Triton EMA per level).

        Bit-exact mathematically to forward_reference (verified < 1e-6 FP32 fwd & bwd)!
        """
        B, S, _ = x_seq.shape
        x_f = x_seq.float()
        x_fresh = psi0_pos.float()
        h_init_list = [t.float() for t in self.split_history(h_init_flat)]
        h_fresh_list = self.project_all(x_fresh)

        # Level 1..L computed sequentially across L=10 levels (NOT across S=512 tokens!)
        h_levels = []
        prev_seq = x_f
        prev_init = x_init.float()
        prev_fresh = x_fresh

        use_kern = bool(use_triton and _HAS_TRITON and x_f.is_cuda)
        for k in range(self.n_levels):
            # Build lag-1 shifted source sequence src_lag[t] = prev[t-1], reset to prev_fresh on resets[t]!
            if S > 1:
                src_lag = torch.cat((prev_init.unsqueeze(1), prev_seq[:, :-1, :]), dim=1)
            else:
                src_lag = prev_init.unsqueeze(1)
            src_lag = torch.where(resets.unsqueeze(-1), prev_fresh.unsqueeze(1), src_lag)

            u_k = self.compress_step(src_lag, k)
            ak = self.alphas[k]
            if ak == 1.0:
                h_k = u_k
            elif use_kern:
                h_k = LinearEMAScan.apply(u_k, h_init_list[k], h_fresh_list[k], resets, ak)
            else:
                h_k = reference_linear_ema(u_k, h_init_list[k], h_fresh_list[k], resets, ak)

            h_levels.append(h_k)
            prev_seq = h_k
            prev_init = h_init_list[k]
            prev_fresh = h_fresh_list[k]

        h_all = torch.cat(h_levels, dim=-1)
        z_all = torch.cat(self.project_all(x_f), dim=-1)
        v_all = z_all - h_all
        return h_all, v_all, z_all

    def trajectory_stats(self, z_all: torch.Tensor, h_all: torch.Tensor, v_all: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Compute continuous per-level trajectory features [s_k, a_k, e_k] -> [B, S, 3 * L].
        - s_k = RMS(V_k)
        - a_k = cosine alignment <Z_k, H_k> / sqrt((||Z_k||^2 + eps)(||H_k||^2 + eps))
        - e_k = RMS(Z_k) - RMS(H_k)
        """
        feats = []
        for k in range(self.n_levels):
            a, b = self.offsets[k], self.offsets[k + 1]
            zk = z_all[..., a:b].float()
            hk = h_all[..., a:b].float()
            vk = v_all[..., a:b].float()
            rms_v = torch.sqrt(vk.pow(2).mean(dim=-1, keepdim=True) + eps)
            rms_z = torch.sqrt(zk.pow(2).mean(dim=-1, keepdim=True) + eps)
            rms_h = torch.sqrt(hk.pow(2).mean(dim=-1, keepdim=True) + eps)
            dot = (zk * hk).sum(dim=-1, keepdim=True)
            nz = zk.pow(2).sum(dim=-1, keepdim=True)
            nh = hk.pow(2).sum(dim=-1, keepdim=True)
            align = dot * torch.rsqrt((nz + eps) * (nh + eps))
            feats.extend((rms_v, align, rms_z - rms_h))
        return torch.cat(feats, dim=-1)

    def _coupled_step(
        self,
        x_prev: torch.Tensor,
        h_prev: torch.Tensor,
        drive_t: torch.Tensor,
        e1_t: torch.Tensor,
        ctrl4_base_t: torch.Tensor,
        w_elem_in: torch.Tensor,
        w_bind_in: torch.Tensor,
        rel_abias: torch.Tensor,
        feedback: torch.Tensor,
        psi0_pos: torch.Tensor,
        h_fresh: torch.Tensor,
        rst_t: torch.Tensor,
        traj_w: torch.Tensor,
        traj_b: torch.Tensor,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single strictly-causal coupled relativistic + multiresolution history step (Stage 3)."""
        B, D = x_prev.shape
        n_tiles = D // 128
        rst = rst_t.unsqueeze(-1)
        xp = torch.where(rst, psi0_pos, x_prev)
        hp = torch.where(rst, h_fresh, h_prev)

        # 1. Strictly lag-1 trajectory stats from committed (X_{t-1}, H_{t-1})
        zp_list = self.project_all(xp)
        hp_list = self.split_history(hp)
        feats = []
        for k in range(self.n_levels):
            zk = zp_list[k]
            hk = hp_list[k]
            vk = zk - hk
            rms_v = torch.sqrt(vk.pow(2).mean(dim=-1, keepdim=True) + eps)
            rms_z = torch.sqrt(zk.pow(2).mean(dim=-1, keepdim=True) + eps)
            rms_h = torch.sqrt(hk.pow(2).mean(dim=-1, keepdim=True) + eps)
            dot = (zk * hk).sum(dim=-1, keepdim=True)
            nz = zk.pow(2).sum(dim=-1, keepdim=True)
            nh = hk.pow(2).sum(dim=-1, keepdim=True)
            align = dot * torch.rsqrt((nz + eps) * (nh + eps))
            feats.extend((rms_v, align, rms_z - rms_h))
        stats = torch.cat(feats, dim=-1)  # [B, 3 * L]
        ctrl4 = (ctrl4_base_t + torch.nn.functional.linear(stats, traj_w, traj_b)).clamp(-6.0, 6.0)

        # 2. Exact Einstein Relativistic Superposition update on X_{t-1} -> X_t
        rates, values, keys, res_vals, binds = drive_t.float().chunk(5, dim=-1)
        c_g = ctrl4[:, 0:2].view(B, 1, 2, 1)
        c_a = ctrl4[:, 2:4].view(B, 1, 2, 1)
        g = torch.sigmoid(rates.view(B, n_tiles, 2, 64) + c_g).reshape(B, D)
        a = 0.5 * torch.sigmoid(rel_abias.float().view(1, n_tiles, 2, 64) + c_a).reshape(B, D)

        e_f = e1_t.float()
        k_v = 1.5 * torch.tanh(keys)
        s = (k_v.view(B, n_tiles, 128) * xp.view(B, n_tiles, 128)).sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(128.0))
        u = values + w_elem_in.float() * e_f + feedback.float() * xp + res_vals * s.expand(B, n_tiles, 128).reshape(B, D)
        pe = xp + g * (3.0 * torch.tanh(u / 3.0) - xp)

        xp_swap = torch.flip(xp.view(B, n_tiles, 2, 64), dims=(2,)).reshape(B, D)
        bind_eff = 1.5 * torch.tanh(binds + w_bind_in.float() * e_f)
        db = 3.0 * torch.tanh((a * bind_eff * xp_swap) / 3.0)
        x_new = (pe + db) / (1.0 + (pe * db) / 9.0)

        # 3. Simultaneous lag-1 history update (strictly from xp, hp_list!)
        h_new_list = []
        for k in range(self.n_levels):
            src = xp if k == 0 else hp_list[k - 1]
            comp = self.compress_step(src, k)
            ak = self.alphas[k]
            if ak == 1.0:
                h_new_list.append(comp)
            else:
                h_new_list.append((1.0 - ak) * hp_list[k] + ak * comp)
        h_new = torch.cat(h_new_list, dim=-1)
        return x_new, h_new

    def coupled_relativistic_forward(
        self,
        drive: torch.Tensor,
        e1: torch.Tensor,
        ctrl4_base: torch.Tensor,
        w_elem_in: torch.Tensor,
        w_bind_in: torch.Tensor,
        rel_abias: torch.Tensor,
        feedback: torch.Tensor,
        x_init: torch.Tensor,
        h_init: torch.Tensor,
        psi0_pos: torch.Tensor,
        resets: torch.Tensor,
        traj_proj: nn.Linear,
        ckpt_seg: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact Stage-3 coupled scan with checkpointed segments (100% causal, 100% chunk-invariant!)."""
        from torch.utils.checkpoint import checkpoint
        B, S, D = e1.shape
        x_cur = x_init.float()
        h_cur = h_init.float()
        psi0_f = psi0_pos.float()
        h_fresh = self.init_history(psi0_f)
        tw = traj_proj.weight.float()
        tb = traj_proj.bias.float()

        def run_seg(x_s, h_s, drv_s, e1_s, cb_s, rst_s, we, wb, ab, fb, p0, hf, w_t, b_t):
            xs, hs = [], []
            xc, hc = x_s, h_s
            for t in range(drv_s.shape[1]):
                xc, hc = self._coupled_step(
                    xc, hc, drv_s[:, t], e1_s[:, t], cb_s[:, t],
                    we, wb, ab, fb, p0, hf, rst_s[:, t], w_t, b_t,
                )
                xs.append(xc)
                hs.append(hc)
            return xc, hc, torch.stack(xs, dim=1), torch.stack(hs, dim=1)

        x_chunks, h_chunks = [], []
        use_ckpt = self.training and torch.is_grad_enabled() and S > ckpt_seg
        for s0 in range(0, S, ckpt_seg):
            s1 = min(S, s0 + ckpt_seg)
            if use_ckpt:
                x_cur, h_cur, x_c, h_c = checkpoint(
                    run_seg, x_cur, h_cur, drive[:, s0:s1], e1[:, s0:s1], ctrl4_base[:, s0:s1],
                    resets[:, s0:s1], w_elem_in, w_bind_in, rel_abias, feedback, psi0_f, h_fresh, tw, tb,
                    use_reentrant=False,
                )
            else:
                x_cur, h_cur, x_c, h_c = run_seg(
                    x_cur, h_cur, drive[:, s0:s1], e1[:, s0:s1], ctrl4_base[:, s0:s1],
                    resets[:, s0:s1], w_elem_in, w_bind_in, rel_abias, feedback, psi0_f, h_fresh, tw, tb,
                )
            x_chunks.append(x_c)
            h_chunks.append(h_c)

        x_all = torch.cat(x_chunks, dim=1)
        h_all = torch.cat(h_chunks, dim=1)
        z_all = torch.cat(self.project_all(x_all), dim=-1)
        v_all = z_all - h_all
        return x_all, h_all, v_all, z_all
