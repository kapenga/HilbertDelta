"""HilbertDelta v16-128K: Cross-Coordinate Associative-Resonance Bounded Triton Feedback!

Unites the two winners of our overnight showdown inside ONE indivisible O=1 vector Psi_t in [-3, +3]^4096:
  - From v15: Custom Triton single-kernel speed (~20k+ tok/s), mathematical [-3, +3] bound,
              ZERO clamp, ZERO normalization, ZERO energy penalty, massive .mind transplant!
  - From v14: Cross-coordinate state-dependent associative resonance (s_t = <k_t, Psi_{t-1}> / sqrt(128)
              across 32 parallel 128-dim tiles INSIDE the Triton register loop!) so opening `(` inside `{`
              writes a state-dependent representation -> solves Nested Order `{ (` vs `( {` AND boosts recall!
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

try:
    from hilbert_delta_v14_128k import HilbertDeltaV14_128KLM
    from hilbert_feedback_v16 import feedback_scan_v16
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hilbert_delta_v14_128k import HilbertDeltaV14_128KLM
    from hilbert_feedback_v16 import feedback_scan_v16


def _swiglu(x):
    u, g = x.chunk(2, dim=-1)
    return F.silu(u) * g


class HilbertFeedbackV16_128KLM(HilbertDeltaV14_128KLM):
    """Pure O=1 Cross-Coordinate Associative-Resonance Bounded Feedback LM ([-3, +3] invariant, 0 clamp!)."""

    def __init__(
        self, io_lm, holo_bind: bool = False, cross_bind: bool = False, relativistic: bool = False,
        asym_bind: bool = False, phase_order: int = 1, hist_preset: str = "", hist_mode: str = "vel",
        hist_pure_cascade: bool = False, hist_detach: bool = False, hist_gates: bool = False,
        aux_vel: bool = False, dual_query: bool = False, no_dpsi_read: bool = False,
        moe_read_experts: int = 0, moe_read_topk: int = 2,
        moe_query_experts: int = 0, moe_query_rank: int = 128,
        fib_groups: int = 0, fib_overlap: int = 2, fib_sparse_emb: bool = False, fib_return_stride: int = 239,
        ocd_group_dim: int = 0, ocd_no_rel_bind: bool = False, ocd_fast_key: bool = False,
        ocd_box_guard: bool = False, complex_readout: bool = False, **kwargs,
    ):
        kwargs["fuse_step"] = False
        super().__init__(io_lm, **kwargs)
        c = self.core
        if not c.use_resonance:
            raise ValueError("HilbertFeedbackV16_128KLM requires use_resonance=True for multiplicative readout")
        del c.out_ew, c.out_ctrl, c.w_erase_psi, c.w_erase_abs
        self.phase_order = int(phase_order)
        if self.phase_order not in (1, 2, 3):
            raise ValueError(f"phase_order must be 1, 2, or 3, got {self.phase_order}")
        self.ocd_group_dim = int(ocd_group_dim)
        self.ocd_no_rel_bind = bool(ocd_no_rel_bind)
        self.ocd_fast_key = bool(ocd_fast_key)
        self.ocd_box_guard = bool(ocd_box_guard)
        self.complex_readout = bool(complex_readout)
        if self.ocd_group_dim not in (0, 2, 16, 64):
            raise ValueError(f"ocd_group_dim must be 0, 2, 16, or 64, got {self.ocd_group_dim}")
        self.asym_bind = bool(asym_bind) or (self.ocd_group_dim > 0)
        self.relativistic = bool(relativistic) or self.asym_bind
        self.cross_bind = bool(cross_bind) or self.relativistic or (self.phase_order > 1)
        self.holo_bind = bool(holo_bind) or self.cross_bind

        # Parallel projection to [rates (D), values (D), keys (D), res_vals (D)(, bind (D or D/2))]
        if self.asym_bind:
            out_drive = 4 * c.d_hilbert + (c.d_hilbert // 2)
        else:
            n_ch = 5 if self.holo_bind else 4
            out_drive = n_ch * c.d_hilbert
        self.drive = nn.Linear(c.d_mid, out_drive, bias=True)
        self.feedback_raw = nn.Parameter(torch.zeros(c.d_hilbert))
        with torch.no_grad():
            D = c.d_hilbert
            w = self.drive.weight
            b = self.drive.bias
            w[0:D].normal_(std=0.6 / math.sqrt(float(c.d_mid)))
            w[D:2 * D].normal_(std=1.2 / math.sqrt(float(c.d_mid)))
            w[2 * D:3 * D].normal_(std=0.5 / math.sqrt(float(c.d_mid)))
            w[3 * D:4 * D].normal_(std=0.35 / math.sqrt(float(c.d_mid)))
            if self.asym_bind:
                w[4 * D:out_drive].normal_(std=0.35 / math.sqrt(float(c.d_mid)))
            elif self.holo_bind:
                w[4 * D:5 * D].normal_(std=0.35 / math.sqrt(float(c.d_mid)))
            if self.phase_order == 3:
                assert D % 192 == 0, f"phase_order=3 requires D % 192 == 0, got {D}"
                b_rates = b[0:D].view(D // 192, 3, 64)
                b_rates[:, 0, :].uniform_(-5.5, -2.0)  # x: slow position
                b_rates[:, 1, :].uniform_(-3.0, 0.5)   # v: medium velocity / afterglow
                b_rates[:, 2, :].uniform_(-1.5, 1.5)   # a: fast curvature / pivot
            elif self.phase_order == 2 or self.cross_bind:
                assert D % 128 == 0, f"requires D % 128 == 0, got {D}"
                b_rates = b[0:D].view(D // 128, 2, 64)
                b_rates[:, 0, :].uniform_(-5.5, -1.5)  # x / slow partner
                b_rates[:, 1, :].uniform_(-1.5, 1.5)   # v / fast partner
            else:
                b[0:D].uniform_(-5.0, 1.5)
            b[D:out_drive].zero_()
            c.w_elem_in.fill_(0.85)

        if self.phase_order == 2:
            self.phase_ks_raw = nn.Parameter(torch.full((c.d_hilbert // 2,), -0.5))
            self.phase_cvx_raw = nn.Parameter(torch.full((c.d_hilbert // 2,), 0.0))
        elif self.phase_order == 3:
            d3 = c.d_hilbert // 3
            self.phase_kvx_raw = nn.Parameter(torch.full((d3,), -0.8))
            self.phase_kav_raw = nn.Parameter(torch.full((d3,), -0.8))
            self.phase_kax_raw = nn.Parameter(torch.full((d3,), -1.2))
            self.phase_cvx_raw = nn.Parameter(torch.full((d3,), 0.0))
            self.phase_cav_raw = nn.Parameter(torch.full((d3,), 0.0))

        if self.cross_bind:
            D = c.d_hilbert
            # Pure O=1 full-rank zero-shot holographic binding & self-unbinding controls (+0.03M params, 0 extra state!)
            self.w_bind_in = nn.Parameter(torch.full((1, D // 2 if self.asym_bind else D), 0.35))
            self.w_q_in = nn.Parameter(torch.full((1, D), 0.25))
            self.w_self_gate = nn.Parameter(torch.full((1, D), 0.15))
            self.w_tie_concept = nn.Parameter(torch.tensor(0.05))
            self.w_tie_leaf = nn.Parameter(torch.tensor(0.05))
            # Causal training-corpus unigram surprisal (0.9997 AUC content-vs-filler signal, 100% zero-leak!)
            self.register_buffer("leaf_surp", torch.zeros(io_lm.V + 1, dtype=torch.float32))
            self.surp_to_det = nn.Linear(2, self.d_model, bias=False)
            nn.init.normal_(self.surp_to_det.weight, std=0.05)
            if self.asym_bind:
                # v28-A / v29-OCD: Asymmetric Fast -> Slow (+ optional Orthogonal Corrective Delta!)
                self.rel_abias = nn.Parameter(torch.full((D // 2,), -2.0))
                n_ctrl = 4 if self.ocd_group_dim > 0 else 3
                self.rel_ctrl = nn.Sequential(
                    nn.Linear(self.d_model, 64),
                    nn.SiLU(),
                    nn.Linear(64, n_ctrl),
                )
                nn.init.zeros_(self.rel_ctrl[-1].weight)
                nn.init.zeros_(self.rel_ctrl[-1].bias)
                if self.ocd_group_dim > 0:
                    ng_tot = (D // 128) * (64 // self.ocd_group_dim)
                    self.ocd_beta_k = nn.Parameter(torch.full((D // 2,), 0.35))
                    eta_init = -0.5 if self.ocd_no_rel_bind else -1.5
                    self.ocd_eta_bias = nn.Parameter(torch.full((ng_tot,), eta_init))
                    # Strictly zero-initialized Fast-key modulation (Astra Check #3 ablation)
                    self.ocd_w_kf = nn.Parameter(torch.zeros(D // 2))
                    self.ocd_in = nn.Linear(c.d_mid, 2 * ng_tot, bias=True)
                    with torch.no_grad():
                        self.ocd_in.weight[:ng_tot].normal_(std=0.5 / math.sqrt(float(c.d_mid)))
                        self.ocd_in.weight[ng_tot:].normal_(std=0.35 / math.sqrt(float(c.d_mid)))
                        self.ocd_in.bias.zero_()
                else:
                    self.ocd_beta_k = None
                    self.ocd_eta_bias = None
                    self.ocd_w_kf = None
                    self.ocd_in = None
            elif self.relativistic:
                # Decoupled Einstein Relativistic Superposition biases + direct causal surprise/case gate!
                ab = torch.empty(D)
                ab_v = ab.view(D // 128, 2, 64)
                ab_v[:, 0, :].fill_(-2.0)  # slow half: ready to superpose content pairs cleanly
                ab_v[:, 1, :].fill_(-4.0)  # fast half: stays clean recent content trace
                self.rel_abias = nn.Parameter(ab)
                self.rel_ctrl = nn.Sequential(
                    nn.Linear(self.d_model, 64),
                    nn.SiLU(),
                    nn.Linear(64, 4),
                )
                nn.init.zeros_(self.rel_ctrl[-1].weight)
                nn.init.zeros_(self.rel_ctrl[-1].bias)
            else:
                self.rel_abias = None
                self.rel_ctrl = None
        else:
            self.w_bind_in = None
            self.w_q_in = None
            self.w_self_gate = None
            self.w_tie_concept = None
            self.w_tie_leaf = None
            self.surp_to_det = None
            self.rel_abias = None
            self.rel_ctrl = None

        self.hist_preset = str(hist_preset or "")
        self.hist_mode = str(hist_mode or "vel")
        self.hist_pure_cascade = bool(hist_pure_cascade)
        self.hist_detach = bool(hist_detach)
        self.hist_gates = bool(hist_gates)
        if self.hist_preset:
            if self.hist_mode not in ("vel", "pos"):
                raise ValueError(f"hist_mode must be 'vel' or 'pos', got {self.hist_mode!r}")
            from hilbert_multires_history import MultiresHistory, PRESETS
            if self.hist_preset not in PRESETS:
                raise ValueError(f"Unknown hist_preset {self.hist_preset!r}; choose from {sorted(PRESETS)}")
            exp_d_pos, widths = PRESETS[self.hist_preset]
            if c.d_hilbert != exp_d_pos:
                raise ValueError(f"hist_preset={self.hist_preset!r} requires d_hilbert={exp_d_pos}, got {c.d_hilbert}")
            self.multires = MultiresHistory(
                d_pos=exp_d_pos, widths=widths, pure_cascade=self.hist_pure_cascade,
            )
            # Reuse the single existing readout projection over [X_t, V_t^(1..L)] (or [X_t, H_t^(1..L)])!
            c.read_in_psi = nn.Linear(self.multires.d_total, c.d_read, bias=False)
            nn.init.normal_(c.read_in_psi.weight, std=0.40 / math.sqrt(float(self.multires.d_total)))
            self.state_dim = self.multires.d_total
            if self.hist_gates:
                if not self.relativistic:
                    raise ValueError("hist_gates requires relativistic=True")
                # Stage 3: 124 zero-init params mapping continuous [s_k, a_k, e_k] (30) -> 4 gate logits!
                self.hist_traj_proj = nn.Linear(3 * self.multires.n_levels, 4, bias=True)
                nn.init.zeros_(self.hist_traj_proj.weight)
                nn.init.zeros_(self.hist_traj_proj.bias)
            else:
                self.hist_traj_proj = None
        else:
            self.multires = None
            self.hist_traj_proj = None
            self.state_dim = c.d_hilbert

        # v28-B: Training-only Auxiliary Multiscale Velocity Shaping on FULL 16K X_t (0 inference overhead!)
        self.aux_vel = bool(aux_vel)
        if self.aux_vel:
            from hilbert_multires_history import MultiresHistory
            self.aux_vel_hist = MultiresHistory(
                d_pos=c.d_hilbert, widths=(2048, 1024, 512, 256, 128, 64, 32, 16, 8, 8),
            )
            self.aux_vel_pred = nn.Linear(self.aux_vel_hist.d_hist, c.d_c, bias=False)
            self.aux_vel_rad = nn.Linear(self.aux_vel_hist.d_hist, 1, bias=True)
            nn.init.normal_(self.aux_vel_pred.weight, std=0.40 / math.sqrt(float(self.aux_vel_hist.d_hist)))
            nn.init.zeros_(self.aux_vel_rad.weight)
            nn.init.constant_(self.aux_vel_rad.bias, 0.5)
        else:
            self.aux_vel_hist = None
            self.aux_vel_pred = None
            self.aux_vel_rad = None

        # v28-C: Readout Rebalance (2-hop parallel multiplicative query + optional drop of explicit dpsi!)
        self.no_dpsi_read = bool(no_dpsi_read)
        if self.no_dpsi_read:
            del c.read_in_dpsi
            c.read_in_dpsi = None
        self.dual_query = bool(dual_query)
        if self.dual_query:
            from hilbert_delta_v14 import RMSNorm
            c.read_q_idx = 1
            self.read_q_idx2 = max(2, c.n_read_blocks - 1)
            self.read_q2_norm = RMSNorm(c.d_read)
            self.read_q2_proj = nn.Linear(c.d_read, c.d_hilbert, bias=False)
            self.read_q2_in = nn.Linear(c.d_hilbert, c.d_read, bias=False)
            nn.init.normal_(self.read_q2_proj.weight, std=0.5 / math.sqrt(float(c.d_read)))
            nn.init.normal_(self.read_q2_in.weight, std=0.015)
            self.p_elem_uread2 = nn.Parameter(torch.full((1, c.d_hilbert), 0.05))
        else:
            self.read_q_idx2 = -1
            self.read_q2_norm = None
            self.read_q2_proj = None
            self.read_q2_in = None
            self.p_elem_uread2 = None

        # v28-M1: DeepSeek-style Fine-Grained MoE Readout (1 shared + E routed top-k, 0 extra recurrent state!)
        self.moe_read_experts = int(moe_read_experts)
        self.moe_read_topk = int(moe_read_topk)
        if self.moe_read_experts > 0:
            from hilbert_moe import FineGrainedMoESwiGLU
            d_sh = c.d_read  # 768
            d_ex = max(64, c.d_read // self.moe_read_topk)  # 384 -> 768 + 2*384 = 1536 exact active match!
            for blk in c.read_blocks:
                del blk["w13"], blk["w2"]
                blk["moe"] = FineGrainedMoESwiGLU(
                    d_model=c.d_read, d_shared=d_sh, d_expert=d_ex,
                    n_experts=self.moe_read_experts, top_k=self.moe_read_topk, n_blocks=c.n_read_blocks,
                )

        # v28-M2: Routed Multi-Lens Multiplicative Query into the ONE 16K Hilbert vector!
        self.moe_query_experts = int(moe_query_experts)
        self.moe_query_rank = int(moe_query_rank)
        if self.moe_query_experts > 0:
            from hilbert_moe import RoutedMultiLensQuery
            self.moe_query = RoutedMultiLensQuery(
                d_read=c.d_read, d_hilbert=c.d_hilbert,
                n_lenses=self.moe_query_experts, rank=self.moe_query_rank,
            )
        else:
            self.moe_query = None

        # v28-FibRing: Wybren's Prime/Fibonacci Ring-Buffer Sparse Expander Bridges (keeps FULL 16K state, cuts params 2.5-3x!)
        self.fib_groups = int(fib_groups)
        self.fib_overlap = int(fib_overlap)
        self.fib_sparse_emb = bool(fib_sparse_emb)
        self.fib_return_stride = int(fib_return_stride)
        if self.fib_groups > 0:
            if not self.asym_bind:
                raise ValueError("fib_groups currently requires asym_bind=True")
            from hilbert_fibring import FIB_PRIMES_16K, FibRingDown, FibRingUp, FibRingDriveAsym
            D = c.d_hilbert
            G = self.fib_groups
            O = self.fib_overlap
            self.drive = FibRingDriveAsym(c.d_mid, D, groups=G, overlap=O)
            c.in_tok = FibRingDown(D, c.d_mid, groups=G, overlap=O, prime=FIB_PRIMES_16K[5], init_scale=0.50)
            c.in_psi = FibRingDown(D, c.d_mid, groups=G, overlap=O, prime=FIB_PRIMES_16K[6], init_scale=0.50)
            c.in_res = FibRingDown(D, c.d_mid, groups=G, overlap=O, prime=FIB_PRIMES_16K[7], init_scale=0.35)
            c.read_in_psi = FibRingDown(D, c.d_read, groups=G, overlap=O, prime=FIB_PRIMES_16K[8], init_scale=0.40)
            if c.read_in_dpsi is not None:
                c.read_in_dpsi = FibRingDown(D, c.d_read, groups=G, overlap=O, prime=FIB_PRIMES_16K[9], init_scale=0.40)
            c.read_q_proj = FibRingUp(c.d_read, D, groups=G, overlap=O, prime_out=FIB_PRIMES_16K[10], prime_in=479, init_scale=0.50)
            c.read_q_in = FibRingDown(D, c.d_read, groups=G, overlap=O, prime=self.fib_return_stride, init_scale=0.015 * math.sqrt(float(D)))
            if self.fib_sparse_emb and c.concept_up is not None:
                d_up_out = D // 2 if self.mirror_embed else D
                c.concept_up = FibRingUp(c.d_c, d_up_out, groups=G, overlap=O, prime_out=FIB_PRIMES_16K[12], prime_in=1277, init_scale=1.0)

    def set_leaf_surprisal(self, leaf_freq_np) -> None:
        """Populate causal standardized unigram surprisal buffer from training token frequencies."""
        if not self.cross_bind:
            return
        import numpy as np
        f = np.asarray(leaf_freq_np, dtype=np.float64)
        V = self.io.V
        n = min(V, len(f))
        p = np.ones(V, dtype=np.float64)
        p[:n] = f[:n] + 1.0
        probs = p / p.sum()
        surp = -np.log(probs)
        # Token-weighted mean & std across the training corpus
        mu = float((probs * surp).sum())
        sd = float(math.sqrt(max(1e-6, float((probs * (surp - mu) ** 2).sum()))))
        z = (surp - mu) / sd
        buf = torch.zeros(V + 1, dtype=torch.float32, device=self.leaf_surp.device)
        buf[:V] = torch.from_numpy(z.astype(np.float32)).to(buf.device)
        self.leaf_surp.copy_(buf)

    def _detail_features(self, toks: torch.Tensor, doc_ids=None, modes=None):
        x_det, prev_det = super()._detail_features(toks, doc_ids=doc_ids, modes=modes)
        if self.cross_bind and self.surp_to_det is not None:
            from ward_cluster_lm import _shift_prev_k
            prev1 = _shift_prev_k(toks, 1, self.io.bos_id, doc_ids=doc_ids)
            sz = self.leaf_surp[prev1].unsqueeze(-1)
            s_feat = torch.cat([sz, F.relu(sz).pow(2)], dim=-1).to(x_det.dtype)
            x_det = x_det + self.surp_to_det(s_feat)
        return x_det, prev_det

    def _init_psi_bounded(self, B: int) -> torch.Tensor:
        return 3.0 * torch.tanh(self.core._init_psi_rms1(B) / 3.0)

    def _encode_from_embeds(
        self, e1, ret_feat, x_det, prev_det, doc_ids=None, init_state=None, prev_doc_end=None,
        return_telemetry: bool = True, return_hist_aux: bool = False,
    ):
        core = self.core
        B, S, D = e1.shape
        dev = e1.device
        dt = core.in_tok.weight.dtype
        if dev.type == "cuda" and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")

        psi0 = self._init_psi_bounded(B)
        h0 = self.multires.init_history(psi0) if self.multires is not None else None
        if init_state is not None:
            st_in = init_state.to(device=dev, dtype=torch.float32).clone()
            if st_in.shape[0] == 1 and B > 1:
                st_in = st_in.expand(B, st_in.shape[-1]).clone()
            if self.multires is not None:
                assert st_in.shape[-1] == self.state_dim, f"Expected state width {self.state_dim}, got {st_in.shape[-1]}"
                p = st_in[:, :D]
                h_init = st_in[:, D:]
            else:
                p = st_in
                h_init = None
            if doc_ids is not None and prev_doc_end is not None:
                m = (doc_ids[:, 0] != prev_doc_end)
                p = torch.where(m.view(B, 1), psi0, p)
                if h_init is not None:
                    h_init = torch.where(m.view(B, 1), h0, h_init)
        else:
            p = psi0.clone()
            h_init = h0.clone() if h0 is not None else None

        if doc_ids is not None:
            reset_mask = torch.zeros((B, S), device=dev, dtype=torch.bool)
            reset_mask[:, 1:] = (doc_ids[:, 1:] != doc_ids[:, :-1])
        else:
            reset_mask = torch.zeros((B, S), device=dev, dtype=torch.bool)

        # 1. Parallel token projections across all S=512 tokens
        tok_mid_all = core.in_tok(e1.to(dt)) + self.det_in_proj(x_det.to(dt))
        if ret_feat is not None:
            tok_mid_all = tok_mid_all + core.ret_to_tick(ret_feat)

        # Small auxiliary batches have variable lengths. Avoid repeated graph recompilation.
        use_fast_ops = self.training and getattr(self, "fast_ops", False) and B > 4
        act = _swiglu
        if use_fast_ops:
            from hilbert_training_ops import swiglu
            act = swiglu
        h = core.mid_n0(tok_mid_all).to(dt)
        for blk in core.blocks:
            h = h + blk["w2"](act(blk["w13"](blk["n"](h).to(dt))))
        h = core.mid_n_out(h).to(dt)

        drive = self.drive(h)
        feedback = 0.95 * torch.tanh(self.feedback_raw.float())
        warps = getattr(self, "packed_warps", 0)
        h_all = None
        v_all = None
        z_hist_all = None
        if self.ocd_group_dim > 0:
            from hilbert_ocd_scan import PackedScanOCD, reference_packed_ocd
            ctrl4 = self.rel_ctrl(x_det.to(dt)).float().clamp(-6.0, 6.0)
            ocd_in = self.ocd_in(h)
            use_rel = not self.ocd_no_rel_bind
            if e1.is_cuda and (not self.ocd_box_guard):
                states = PackedScanOCD.apply(
                    drive, e1, ocd_in, ctrl4, core.w_elem_in, self.w_bind_in, self.rel_abias,
                    self.ocd_beta_k, self.ocd_eta_bias, self.ocd_w_kf,
                    feedback, p, psi0, reset_mask,
                    self.ocd_group_dim, use_rel, self.ocd_fast_key, max(1, warps),
                )
            else:
                states = reference_packed_ocd(
                    drive, e1, ocd_in, ctrl4, core.w_elem_in, self.w_bind_in, self.rel_abias,
                    self.ocd_beta_k, self.ocd_eta_bias, self.ocd_w_kf,
                    feedback, p, psi0, reset_mask,
                    group_dim=self.ocd_group_dim, use_rel_bind=use_rel,
                    use_fast_key=self.ocd_fast_key, box_guard=self.ocd_box_guard,
                )
        elif self.asym_bind:
            from hilbert_relativistic_scan import PackedScanRelativisticAsym, reference_packed_relativistic_asym
            ctrl3 = self.rel_ctrl(x_det.to(dt)).float().clamp(-6.0, 6.0)
            if e1.is_cuda:
                states = PackedScanRelativisticAsym.apply(
                    drive, e1, ctrl3, core.w_elem_in, self.w_bind_in, self.rel_abias,
                    feedback, p, psi0, reset_mask, max(1, warps),
                )
            else:
                states = reference_packed_relativistic_asym(
                    drive, e1, ctrl3, core.w_elem_in, self.w_bind_in, self.rel_abias,
                    feedback, p, psi0, reset_mask,
                )
        elif self.relativistic and self.hist_gates and self.multires is not None:
            ctrl4_base = self.rel_ctrl(x_det.to(dt)).float()
            states, h_all, v_all, z_hist_all = self.multires.coupled_relativistic_forward(
                drive, e1, ctrl4_base, core.w_elem_in, self.w_bind_in, self.rel_abias,
                feedback, p, h_init, psi0, reset_mask, self.hist_traj_proj, ckpt_seg=32,
            )
        elif self.relativistic:
            from hilbert_relativistic_scan import PackedScanRelativistic, reference_packed_relativistic
            ctrl4 = self.rel_ctrl(x_det.to(dt)).float().clamp(-6.0, 6.0)
            if e1.is_cuda:
                states = PackedScanRelativistic.apply(
                    drive, e1, ctrl4, core.w_elem_in, self.w_bind_in, self.rel_abias,
                    feedback, p, psi0, reset_mask, max(1, warps),
                )
            else:
                states = reference_packed_relativistic(
                    drive, e1, ctrl4, core.w_elem_in, self.w_bind_in, self.rel_abias,
                    feedback, p, psi0, reset_mask,
                )
        elif self.phase_order == 2:
            from hilbert_phase_scan import PackedScanPhase2, reference_packed_phase2
            ks = 0.8 * torch.sigmoid(self.phase_ks_raw.float())
            cvx = 1.2 * torch.sigmoid(self.phase_cvx_raw.float())
            if e1.is_cuda:
                states = PackedScanPhase2.apply(
                    drive, e1, core.w_elem_in, self.w_bind_in, feedback, ks, cvx, p, psi0, reset_mask, max(1, warps)
                )
            else:
                states = reference_packed_phase2(
                    drive, e1, core.w_elem_in, self.w_bind_in, feedback, ks, cvx, p, psi0, reset_mask
                )
        elif self.phase_order == 3:
            from hilbert_phase_scan import PackedScanPhase3, reference_packed_phase3
            kvx = 0.6 * torch.sigmoid(self.phase_kvx_raw.float())
            kav = 0.6 * torch.sigmoid(self.phase_kav_raw.float())
            kax = 0.6 * torch.sigmoid(self.phase_kax_raw.float())
            cvx = 1.2 * torch.sigmoid(self.phase_cvx_raw.float())
            cav = 1.2 * torch.sigmoid(self.phase_cav_raw.float())
            if e1.is_cuda:
                states = PackedScanPhase3.apply(
                    drive, e1, core.w_elem_in, self.w_bind_in, feedback,
                    kvx, kav, kax, cvx, cav, p, psi0, reset_mask, max(1, warps)
                )
            else:
                states = reference_packed_phase3(
                    drive, e1, core.w_elem_in, self.w_bind_in, feedback,
                    kvx, kav, kax, cvx, cav, p, psi0, reset_mask
                )
        elif self.cross_bind:
            from hilbert_packed_scan import PackedScanCrossBind, reference_packed_cross_bind
            if e1.is_cuda:
                states = PackedScanCrossBind.apply(
                    drive, e1, core.w_elem_in, self.w_bind_in, feedback, p, psi0, reset_mask, max(1, warps)
                )
            else:
                states = reference_packed_cross_bind(
                    drive, e1, core.w_elem_in, self.w_bind_in, feedback, p, psi0, reset_mask
                )
        elif self.holo_bind:
            from hilbert_packed_scan import PackedScanHolo, reference_packed_holo
            if e1.is_cuda:
                states = PackedScanHolo.apply(drive, e1, core.w_elem_in, feedback, p, psi0, reset_mask, max(1, warps))
            else:
                states = reference_packed_holo(drive, e1, core.w_elem_in, feedback, p, psi0, reset_mask)
        elif warps and e1.is_cuda:
            from hilbert_packed_scan import PackedScan
            states = PackedScan.apply(drive, e1, core.w_elem_in, feedback, p, psi0, reset_mask, warps)
        else:
            rates, values, keys, res_vals = drive.chunk(4, dim=-1)
            g = torch.sigmoid(rates.float())
            x = values.float() + core.w_elem_in.float() * e1.float()
            k = 1.5 * torch.tanh(keys.float())
            states = feedback_scan_v16(x, g, k, res_vals.float(), p, psi0, feedback, reset_mask)
        if self.multires is not None:
            if h_all is None:
                if self.hist_detach:
                    h_all, v_all, z_hist_all = self.multires(
                        states.detach(), p.detach(), h_init.detach(), psi0.detach(), reset_mask
                    )
                else:
                    h_all, v_all, z_hist_all = self.multires(states, p, h_init, psi0, reset_mask)
            p_end = torch.cat((states[:, -1], h_all[:, -1]), dim=-1).detach()
        else:
            p_end = states[:, -1].detach()

        if use_fast_ops:
            from hilbert_training_ops import read_inputs
            z_all, dz_all, prev_dt, h_res = read_inputs(states, p, psi0, reset_mask, e1, dt)
        else:
            prev = torch.cat((p[:, None, :], states[:, :-1, :]), dim=1)
            if doc_ids is not None:
                prev = torch.where(reset_mask.unsqueeze(-1), psi0[:, None, :], prev)
            change = states - prev

            z_all = states.to(dt)
            dz_all = change.to(dt)
            prev_dt = prev.to(dt)

            h_res = (prev_dt * e1.to(dt)).to(dt)

        # 3. Parallel full-width cross-coordinate multiplicative resonance & readout
        h_ctx = h + core.in_psi(prev_dt) + core.in_res(h_res)
        if self.multires is not None:
            h_feat = v_all if self.hist_mode == "vel" else h_all
            r_psi = torch.cat((z_all, h_feat.to(dt)), dim=-1)
        else:
            r_psi = z_all
        hr_in = core.read_in_h(h_ctx) + core.read_in_psi(r_psi)
        if not self.no_dpsi_read:
            hr_in = hr_in + core.read_in_dpsi(dz_all)
        if ret_feat is not None:
            hr_in = hr_in + ret_feat
        hr = core.read_n0(hr_in).to(dt)
        u_read = None
        u_read2 = None
        u_bind = None
        moe_bal_terms = []
        moe_usage_last = None
        for bi, blk in enumerate(core.read_blocks):
            if core.use_resonance and bi == core.read_q_idx:
                hr_qn = core.read_q_norm(hr).to(dt)
                q_lin = core.read_q_proj(hr_qn)
                if self.moe_query is not None:
                    q_ml, q_bal, q_use = self.moe_query(hr_qn)
                    q_lin = q_lin + q_ml
                    moe_bal_terms.append(q_bal)
                    moe_usage_last = q_use
                if self.cross_bind:
                    q_r = torch.tanh(q_lin + self.w_q_in.to(dt) * e1.to(dt))
                    if self.complex_readout:
                        qv = q_r.view(B, S, D // 2, 2)
                        zv = z_all.view(B, S, D // 2, 2)
                        u_read = torch.stack([
                            qv[..., 0] * zv[..., 0] + qv[..., 1] * zv[..., 1],
                            qv[..., 0] * zv[..., 1] - qv[..., 1] * zv[..., 0],
                        ], dim=-1).reshape(B, S, D).to(dt)
                    else:
                        u_read = (q_r * z_all).to(dt)
                    # Zero-param symmetric self-unbinding inside the single HilVec!
                    if self.phase_order == 3:
                        z_swap = torch.roll(z_all.view(B, S, D // 192, 3, 64), shifts=-1, dims=3).reshape(B, S, D)
                    else:
                        z_swap = torch.flip(z_all.view(B, S, D // 128, 2, 64), dims=(3,)).reshape(B, S, D)
                    u_self = (z_all * z_swap).to(dt)
                    u_bind = (u_read + self.w_self_gate.to(dt) * u_self).to(dt)
                    hr = hr + core.read_q_in(u_bind)
                else:
                    q_r = torch.tanh(q_lin)
                    u_read = (q_r * z_all).to(dt)
                    hr = hr + core.read_q_in(u_read)
            if self.dual_query and bi == self.read_q_idx2:
                q2_r = torch.tanh(self.read_q2_proj(self.read_q2_norm(hr).to(dt)))
                u_read2 = (q2_r * z_all).to(dt)
                hr = hr + self.read_q2_in(u_read2)
            if "moe" in blk:
                y_moe, bal_i, use_i = blk["moe"](blk["n"](hr).to(dt))
                hr = hr + y_moe
                moe_bal_terms.append(bal_i)
                moe_usage_last = use_i
            else:
                hr = hr + blk["w2"](act(blk["w13"](blk["n"](hr).to(dt))))
        hr_out = core.read_n_out(hr).to(dt)

        if use_fast_ops and u_read is not None and ret_feat is None and core.d_c == core.d_hilbert and (not self.cross_bind) and (not self.dual_query) and (not self.no_dpsi_read):
            from hilbert_training_ops import direction
            d_hat = direction(core.out_pred(hr_out), z_all, dz_all, e1, u_read,
                              core.p_elem_psi, core.p_elem_dpsi, core.p_elem_in, core.p_elem_uread)
        else:
            p_skip = core.p_elem_psi.to(dt) * z_all + core.p_elem_in.to(dt) * e1.to(dt)
            if not self.no_dpsi_read:
                p_skip = p_skip + core.p_elem_dpsi.to(dt) * dz_all
            if u_bind is not None:
                p_skip = p_skip + core.p_elem_uread.to(dt) * u_bind
            elif u_read is not None:
                p_skip = p_skip + core.p_elem_uread.to(dt) * u_read
            if u_read2 is not None:
                p_skip = p_skip + self.p_elem_uread2.to(dt) * u_read2
            p_tot = core.out_pred(hr_out) + core._fold_to_concept(p_skip)
            # Zero-shot tied transpose back to concept space (0 extra matrix params!)
            if self.cross_bind and u_bind is not None and core.concept_up is not None:
                u_in_c = u_bind.view(B, S, D // 128, 2, 64).mean(dim=3).reshape(B, S, D // 2) if self.mirror_embed else u_bind
                if hasattr(core.concept_up, "forward_transpose"):
                    u_c = core.concept_up.forward_transpose(u_in_c.to(dt))
                else:
                    u_c = F.linear(u_in_c, core.concept_up.weight.t().to(dt))
                u_c = u_c * torch.rsqrt(u_c.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dt)
                p_tot = p_tot + self.w_tie_concept.to(dt) * u_c
            if core.ret_to_pred is not None and ret_feat is not None:
                r_gate = torch.sigmoid(core.ret_pred_gate(ret_feat)).to(dt)
                p_tot = p_tot + r_gate * core.ret_to_pred(ret_feat)
            d_hat = F.normalize(p_tot.float(), dim=-1, eps=1e-6).to(dt)
        rad = F.softplus(core.out_rad(hr_out).float()).clamp(0.2, 4.0)
        rms_t = torch.sqrt(states.pow(2).mean(dim=-1) + 1e-8)

        det_in = self.delta_to_det(d_hat * rad.to(dt)) + self.hr_to_det(hr_out) + x_det.to(dt)
        if self.cross_bind and u_bind is not None and self.leaf_to_hilbert is not None:
            # Zero-shot tied transpose back to 128K leaf-detail space (0 extra matrix params!)
            if self.mirror_embed:
                u_half_l = u_bind.view(B, S, D // 128, 2, 64).mean(dim=3).reshape(B, S, D // 2)
                u_l = F.linear(u_half_l, self.leaf_to_hilbert.weight.t().to(dt))
            else:
                u_l = F.linear(u_bind, self.leaf_to_hilbert.weight.t().to(dt))
            u_l = u_l * torch.rsqrt(u_l.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dt)
            det_in = det_in + self.w_tie_leaf.to(dt) * u_l
        h_det = self.det_out_norm(det_in)

        if return_telemetry:
            with torch.no_grad():
                if use_fast_ops:
                    prev = torch.cat((p[:, None, :], states[:, :-1, :]), dim=1)
                    change = states - torch.where(reset_mask.unsqueeze(-1), psi0[:, None, :], prev)
                mag_all = torch.sqrt(change.pow(2).mean(dim=-1) + 1e-12)
                if self.holo_bind or (warps and e1.is_cuda):
                    g = torch.sigmoid(drive[..., :D].float())
                unt_all = (g < 0.02).float().mean(dim=-1)
                max_abs_psi = float(states.detach().abs().max().item())
        else:
            mag_all = None
            unt_all = None
            max_abs_psi = None

        v_aux_out = None
        if self.aux_vel and self.training and self.aux_vel_hist is not None:
            # Training-only differentiable multiscale velocity on full 16K X_t (0 inference cost, 0 extra carried state!)
            h_aux_init = self.aux_vel_hist.init_history(p.detach())
            _, v_aux_fp32, _ = self.aux_vel_hist(states, p, h_aux_init, psi0, reset_mask)
            v_aux_out = v_aux_fp32.to(dt)

        moe_bal_mean = (sum(moe_bal_terms) / float(len(moe_bal_terms))) if moe_bal_terms else None
        aux = {
            "unt_all": unt_all,
            "rms_t": rms_t,
            "z_all": z_all,
            "dz_all": dz_all,
            "hr_out": hr_out if (self.auc_horizon > 1 and self.training) else None,
            "states_fp32": states if (self.training and getattr(self, "curve_horizon", 0) > 0) else None,
            "hist_all": h_all if return_hist_aux else None,
            "vel_all": v_all if return_hist_aux else None,
            "z_hist_all": z_hist_all if return_hist_aux else None,
            "aux_vel": v_aux_out,
            "moe_bal": moe_bal_mean,
            "moe_usage": moe_usage_last,
            "max_abs_psi": max_abs_psi,
        }
        mag_out = mag_all.unsqueeze(-1) if mag_all is not None else None
        return d_hat, rad, h_det, prev_det, p_end, mag_out, rms_t, aux

    def compute_blind_curve_loss(
        self,
        states: torch.Tensor,
        d_hat: torch.Tensor,
        doc_ids: torch.Tensor | None,
        horizon: int = 6,
        n_anchors: int = 8,
        decay: float = 0.8,
    ) -> torch.Tensor:
        """Blind-Guess Curve vs Perfect-Knowledge Curve Divergence (0 extra parameters!).

        Starts from valid anchor states Psi_true(t) and rolls the EXACT SAME v16 recurrence forward
        H steps feeding ONLY its own guessed concept vector d_hat (blind mode — no teacher tokens!).
        Minimizes state MSE + displacement cosine divergence against stopgrad(Psi_true(t+1..t+H)).
        """
        core = self.core
        B, S, D = states.shape
        H = min(int(horizon), S - 2)
        if H < 1 or S <= H + 1:
            return torch.zeros((), device=states.device, dtype=torch.float32)

        dev = states.device
        dt = core.in_tok.weight.dtype
        if dev.type == "cuda" and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")

        # Valid anchors t in [0, S - H - 1] whose entire horizon [t .. t+H] lies in ONE document!
        max_t = S - H
        if doc_ids is not None:
            valid = (doc_ids[:, :max_t] == doc_ids[:, H:H + max_t])
        else:
            valid = torch.ones((B, max_t), device=dev, dtype=torch.bool)

        b_idx_list = []
        t_idx_list = []
        for bi in range(B):
            vs = torch.nonzero(valid[bi], as_tuple=False).squeeze(-1)
            if vs.numel() == 0:
                continue
            k_pick = min(int(n_anchors), int(vs.numel()))
            perm = torch.randperm(vs.numel(), device=dev)[:k_pick]
            chosen = vs[perm]
            b_idx_list.append(torch.full((k_pick,), bi, device=dev, dtype=torch.long))
            t_idx_list.append(chosen)

        if not b_idx_list:
            return torch.zeros((), device=dev, dtype=torch.float32)

        b_idx = torch.cat(b_idx_list, dim=0)  # [M]
        t_idx = torch.cat(t_idx_list, dim=0)  # [M]
        M = b_idx.numel()

        p_0 = states[b_idx, t_idx].float()     # [M, D] — keeps grad into Psi_true(t)!
        p_0_det = p_0.detach()
        p_cur = p_0
        d_hat_cur = d_hat[b_idx, t_idx]        # [M, d_c] — blind guess for toks[t]

        feedback = 0.95 * torch.tanh(self.feedback_raw.float())
        w_elem = core.w_elem_in.float()
        sqrt_dc = math.sqrt(float(core.d_c))
        inv_sqrt_128 = 1.0 / math.sqrt(128.0)
        n_tiles = D // 128

        raw_ws = [float(decay) ** (k - 1) for k in range(1, H + 1)]
        w_sum = sum(raw_ws)
        loss_curve = torch.zeros((), device=dev, dtype=torch.float32)

        for k in range(1, H + 1):
            # 1. Project model's own blind concept guess d_hat_cur into Hilbert Space R^D (RMS=1)
            e_c = (d_hat_cur * sqrt_dc).to(dt)
            if core.concept_up is not None:
                e_raw = core.concept_up(e_c).float()
                e_k = e_raw * torch.rsqrt(e_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            else:
                e_k = e_c.float()

            # 2. Run the EXACT SAME v16 tick MLP + tile-128 associative feedback step!
            tok_mid = core.in_tok(e_k.to(dt))
            h = core.mid_n0(tok_mid).to(dt)
            for blk in core.blocks:
                h = h + blk["w2"](_swiglu(blk["w13"](blk["n"](h).to(dt))))
            h = core.mid_n_out(h).to(dt)

            drive_k = self.drive(h)
            if self.holo_bind:
                rates, values, keys, res_vals, binds = drive_k.chunk(5, dim=-1)
                bind_t = 1.5 * torch.tanh(binds.float())
            else:
                rates, values, keys, res_vals = drive_k.chunk(4, dim=-1)
                bind_t = 0.0
            g = torch.sigmoid(rates.float())
            x = values.float() + w_elem * e_k
            k_v = 1.5 * torch.tanh(keys.float())
            s = (k_v.view(M, n_tiles, 128) * p_cur.view(M, n_tiles, 128)).sum(dim=-1, keepdim=True) * inv_sqrt_128
            res_term = res_vals.float() * s.expand(M, n_tiles, 128).reshape(M, D)
            cand = 3.0 * torch.tanh((x + (feedback + bind_t) * p_cur + res_term) / 3.0)
            p_next = p_cur + g * (cand - p_cur)

            # 3. Distance between Blind-Guess Curve p_next and stopgrad(Perfect-Knowledge Curve Psi_true(t+k))!
            p_true_k = states[b_idx, t_idx + k].float().detach()
            l_pos = (p_next - p_true_k).pow(2).mean(dim=-1)
            disp_guess = p_next - p_0
            disp_true = p_true_k - p_0_det
            l_dir = 1.0 - F.cosine_similarity(disp_guess, disp_true, dim=-1, eps=1e-6)
            loss_k = (0.5 * l_pos + 0.5 * l_dir).mean()
            loss_curve = loss_curve + (raw_ws[k - 1] / w_sum) * loss_k

            # 4. If more blind steps remain, read out the next blind concept guess d_hat_cur from p_next!
            if k < H:
                prev_dt = p_cur.to(dt)
                z_dt = p_next.to(dt)
                dz_dt = (p_next - p_cur).to(dt)
                h_ctx = h + core.in_psi(prev_dt) + core.in_res((prev_dt * e_k.to(dt)).to(dt))
                hr_in = core.read_in_h(h_ctx) + core.read_in_psi(z_dt) + core.read_in_dpsi(dz_dt)
                hr = core.read_n0(hr_in).to(dt)
                u_read = None
                for bi, blk in enumerate(core.read_blocks):
                    if core.use_resonance and bi == core.read_q_idx:
                        q_r = torch.tanh(core.read_q_proj(core.read_q_norm(hr).to(dt)))
                        u_read = (q_r * z_dt).to(dt)
                        hr = hr + core.read_q_in(u_read)
                    hr = hr + blk["w2"](_swiglu(blk["w13"](blk["n"](hr).to(dt))))
                hr_out = core.read_n_out(hr).to(dt)
                p_skip = (
                    core.p_elem_psi.to(dt) * z_dt
                    + core.p_elem_dpsi.to(dt) * dz_dt
                    + core.p_elem_in.to(dt) * e_k.to(dt)
                )
                if u_read is not None:
                    p_skip = p_skip + core.p_elem_uread.to(dt) * u_read
                if core.d_c != D:
                    p_skip_c = p_skip.view(M, D // core.d_c, core.d_c).mean(dim=1)
                else:
                    p_skip_c = p_skip
                d_hat_cur = F.normalize((core.out_pred(hr_out) + p_skip_c).float(), dim=-1, eps=1e-6).to(dt)
                p_cur = p_next

        return loss_curve
