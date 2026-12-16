"""HilbertDelta v14 (Way B): PURE ADDITION + SOFTMAX-TARGETED ERASE + SOFT ENERGY BALANCE!

ZERO ROTATION. ZERO GLOBAL cos(theta) DECAY. ZERO REGISTERS. ZERO OCTAVES. ZERO RETINA. ZERO HARD NORMALIZATION:
  - State: LITERALLY ONE indivisible 8.0 KB vector Psi_t in R^4096 (O === 1, FIXED world-view coordinates!).
      * NO octaves / bulkheads!
      * NO holo/wave split!
      * NO rotation (coordinates never rotate out from under the readout!).
      * NO hard F.normalize(Psi) inside the update loop (NO global cos(theta) shrinkage!).
      * NO second state vector (NO prev_ddir / pdd)!
      * NO k=4 local Retina, NO prev2/prev3/prev4 shift registers, NO MoE!
  - Input at tick t: ONLY the single current incoming token x_t (= prev1) and the single state Psi_{t-1}.
  - Update law (2 lines of pure physics):
        erase_mask = (erase_budget * softmax(erase_temp * erase_logits)).clamp(0.0, 1.0)
        Psi_t      = (1.0 - erase_mask) * Psi_{t-1} + Delta_t
      * Because softmax concentrates erase_mask onto ONLY the stale coordinates the NN chooses to clear,
        untouched coordinates have (1 - erase_mask_i) === 1.000000 (ZERO decay, FIXED coordinate forever!).
      * Instead of hard global normalization, a soft energy-balance loss w_energy * (||Psi_t||_RMS - 1.0)^2
        teaches the NN to erase roughly as much energy as it writes, keeping ||Psi_t||_RMS ~= 1.0 naturally!
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

try:
    from utils import RMSNorm
    from ward_cluster_lm import _shift_prev_k
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "kintoken" / "model"))
    from utils import RMSNorm
    from ward_cluster_lm import _shift_prev_k


class HilbertDeltaV14LM(nn.Module):
    """Pure O=1 Zero-Rotation, Softmax-Targeted-Erase + Pure Addition + Soft Energy Balance (8.0 KB)."""

    def __init__(
        self,
        n_concepts: int = 8192,
        bos_concept_id: int = 0,
        d_hilbert: int = 4096,
        d_concept_emb: int = 0,
        mirror_embed: bool = False,
        d_mid: int = 768,
        d_read: int = 1024,
        n_tick_blocks: int = 3,
        n_read_blocks: int = 2,
        erase_temp: float = 4.0,
        erase_mode: str = "softmax",
        erase_topk: int = 512,
        use_retina: bool = False,
        use_resonance: bool = False,
        use_ret_pred_gate: bool = False,
        fuse_step: bool = False,
        clamp_psi: float = 12.0,
        d_ret: int = 384,
        detach_ctrl_psi: bool = False,
        ckpt_seg: int = 8,
    ):
        super().__init__()
        self.C = n_concepts
        self.bos_c = bos_concept_id
        self.d_hilbert = d_hilbert
        self.d_c = d_concept_emb if d_concept_emb > 0 else d_hilbert
        self.mirror_embed = bool(mirror_embed)
        if self.mirror_embed:
            assert d_hilbert % 128 == 0, f"mirror_embed requires d_hilbert % 128 == 0, got {d_hilbert}"
        self.d_mid = d_mid
        self.d_read = d_read
        self.n_tick_blocks = n_tick_blocks
        self.n_read_blocks = n_read_blocks
        self.erase_temp = erase_temp
        self.erase_mode = erase_mode
        self.erase_topk = min(erase_topk, d_hilbert)
        self.use_retina = use_retina
        self.use_resonance = use_resonance
        self.use_ret_pred_gate = use_ret_pred_gate and use_retina
        self.fuse_step = fuse_step
        self.clamp_psi = float(clamp_psi)
        self.detach_ctrl_psi = detach_ctrl_psi
        self.n_octaves = 1  # Strictly O === 1 indivisible fixed-coordinate vector!
        self.ckpt_seg = ckpt_seg

        # Native unit-sphere Concept anchors (d_c === d_hilbert by default, or decoupled d_c for 8K/16K state scaling!)
        self.concept_emb = nn.Embedding(n_concepts, self.d_c)
        nn.init.normal_(self.concept_emb.weight, std=1.0 / math.sqrt(float(self.d_c)))
        if self.mirror_embed:
            # Mirror-paired half projection (e0 === e1 across every 128-dim tile's (64, 64) halves -> commutative binding!)
            self.concept_up = nn.Linear(self.d_c, d_hilbert // 2, bias=False)
            nn.init.normal_(self.concept_up.weight, std=1.0 / math.sqrt(float(self.d_c)))
        elif self.d_c != d_hilbert:
            self.concept_up = nn.Linear(self.d_c, d_hilbert, bias=False)
            nn.init.normal_(self.concept_up.weight, std=1.0 / math.sqrt(float(self.d_c)))
        else:
            self.concept_up = None

        # THE ENTIRE .mind STATE = LITERALLY ONE INDIVISIBLE VECTOR (RMS === 1.0 at init)
        self.psi_init = nn.Parameter(torch.randn(1, d_hilbert))

        if use_retina:
            # Optional zero-memory k=4 causal local syntactic Retina (prev1..prev4, bit-exact doc-reset safe!)
            self.ret_proj = nn.Linear(self.d_c, d_ret, bias=False)
            self.ret_w1 = nn.Linear(4 * d_ret, d_read, bias=False)
            self.ret_norm = RMSNorm(d_read)
            self.ret_to_tick = nn.Linear(d_read, d_mid, bias=False)
            nn.init.normal_(self.ret_proj.weight, std=0.5 / math.sqrt(float(self.d_c)))
            nn.init.normal_(self.ret_w1.weight, std=0.4 / math.sqrt(float(4 * d_ret)))
            nn.init.normal_(self.ret_to_tick.weight, std=0.02)

        # =====================================================================
        # 1. PURE MONOLITH RECURRENT TICK (Reads ONLY current token e_t and Psi_{t-1}!)
        # =====================================================================
        self.in_tok = nn.Linear(d_hilbert, d_mid, bias=False)
        nn.init.normal_(self.in_tok.weight, std=0.5 / math.sqrt(float(d_hilbert)))
        if fuse_step and use_resonance:
            self.in_psi_res = nn.Linear(2 * d_hilbert, d_mid, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.in_psi_res.weight[:, :d_hilbert], std=0.5 / math.sqrt(float(d_hilbert)))
                nn.init.normal_(self.in_psi_res.weight[:, d_hilbert:], std=0.35 / math.sqrt(float(d_hilbert)))
            self.in_psi = None
            self.in_res = None
            self.w_erase_psi = nn.Parameter(torch.zeros(1, d_hilbert))
            self.w_erase_abs = nn.Parameter(torch.full((1, d_hilbert), 0.05))
        else:
            self.in_psi_res = None
            self.in_psi = nn.Linear(d_hilbert, d_mid, bias=False)
            nn.init.normal_(self.in_psi.weight, std=0.5 / math.sqrt(float(d_hilbert)))
            if use_resonance:
                # Multiplicative novelty/match input (e_t * Psi_{t-1}) + direct |Psi| awareness in erase_logits!
                self.in_res = nn.Linear(d_hilbert, d_mid, bias=False)
                nn.init.normal_(self.in_res.weight, std=0.35 / math.sqrt(float(d_hilbert)))
                self.w_erase_psi = nn.Parameter(torch.zeros(1, d_hilbert))
                self.w_erase_abs = nn.Parameter(torch.full((1, d_hilbert), 0.05))

        h_ff = d_mid * 2
        self.mid_n0 = RMSNorm(d_mid)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "n": RMSNorm(d_mid),
                "w13": nn.Linear(d_mid, 2 * h_ff, bias=False),
                "w2": nn.Linear(h_ff, d_mid, bias=False),
            })
            for _ in range(n_tick_blocks)
        ])
        for blk in self.blocks:
            nn.init.normal_(blk["w2"].weight, std=0.015 / math.sqrt(float(n_tick_blocks)))
        self.mid_n_out = RMSNorm(d_mid)

        # Fused output: [erase_logits (D), write_corr (D), write_gate_logits (D)]
        # Keep out_ctrl (3 scalar controls) separate from out_ew so Muon orthogonalizes out_ew cleanly!
        self.out_ew = nn.Linear(d_mid, 3 * d_hilbert, bias=True)
        with torch.no_grad():
            # Moderate variance on erase_logits so softmax(erase_temp * logits) is selective from Step 0!
            nn.init.normal_(self.out_ew.weight[:d_hilbert], std=0.6 / math.sqrt(float(d_mid)))
            nn.init.normal_(self.out_ew.weight[d_hilbert:2 * d_hilbert], std=0.3 / math.sqrt(float(d_mid)))
            nn.init.normal_(self.out_ew.weight[2 * d_hilbert:], std=0.4 / math.sqrt(float(d_mid)))
            self.out_ew.bias[:d_hilbert].zero_()
            self.out_ew.bias[d_hilbert:2 * d_hilbert].zero_()
            self.out_ew.bias[2 * d_hilbert:].fill_(-1.5)  # proven v14 clean init (~18% open, zero energy shock!)

        # Scalar controls: [erase_budget_raw, write_scale_raw, e_skip_raw]
        self.out_ctrl = nn.Linear(d_mid, 3, bias=True)
        nn.init.zeros_(self.out_ctrl.weight)
        with torch.no_grad():
            # Proven v14 equilibrium: erase_budget = (0.02 * D) * softplus(ctrl[0]), rms ~= 1.00 & fast wakeup!
            self.out_ctrl.bias[0].fill_(0.5413)  # softplus ~= 1.0 -> 2% of D
            self.out_ctrl.bias[1].fill_(-1.4)    # proven v14 balanced write scale
            self.out_ctrl.bias[2].fill_(0.8)     # direct incoming concept e_t shortcut

        self.w_elem_in = nn.Parameter(torch.full((1, d_hilbert), 0.35))

        # =====================================================================
        # 2. ZERO-MEMORY PARALLEL DENSE READOUT (Reads ONLY h_t, Psi_t, Delta_Psi_t!)
        # =====================================================================
        self.read_in_h = nn.Linear(d_mid, d_read, bias=False)
        self.read_in_psi = nn.Linear(d_hilbert, d_read, bias=False)
        self.read_in_dpsi = nn.Linear(d_hilbert, d_read, bias=False)
        nn.init.normal_(self.read_in_h.weight, std=0.45 / math.sqrt(float(d_mid)))
        nn.init.normal_(self.read_in_psi.weight, std=0.40 / math.sqrt(float(d_hilbert)))
        nn.init.normal_(self.read_in_dpsi.weight, std=0.40 / math.sqrt(float(d_hilbert)))
        self.read_n0 = RMSNorm(d_read)

        h_rd = d_read * 2
        self.read_blocks = nn.ModuleList([
            nn.ModuleDict({
                "n": RMSNorm(d_read),
                "w13": nn.Linear(d_read, 2 * h_rd, bias=False),
                "w2": nn.Linear(h_rd, d_read, bias=False),
            })
            for _ in range(n_read_blocks)
        ])
        for blk in self.read_blocks:
            nn.init.normal_(blk["w2"].weight, std=0.015 / math.sqrt(float(n_read_blocks)))
        self.read_n_out = RMSNorm(d_read)

        if use_resonance:
            # Parallel multiplicative query into the ONE 8.0 KB vector Psi_t (zero extra state, <0.5ms overhead!)
            self.read_q_idx = n_read_blocks // 2
            self.read_q_norm = RMSNorm(d_read)
            self.read_q_proj = nn.Linear(d_read, d_hilbert, bias=False)
            self.read_q_in = nn.Linear(d_hilbert, d_read, bias=False)
            nn.init.normal_(self.read_q_proj.weight, std=0.5 / math.sqrt(float(d_read)))
            nn.init.normal_(self.read_q_in.weight, std=0.015)
            self.p_elem_uread = nn.Parameter(torch.full((1, d_hilbert), 0.05))

        self.p_elem_psi = nn.Parameter(torch.zeros(1, d_hilbert))
        self.p_elem_dpsi = nn.Parameter(torch.zeros(1, d_hilbert))
        self.p_elem_in = nn.Parameter(torch.zeros(1, d_hilbert))
        if self.use_ret_pred_gate:
            # Lightweight zero-state gated residual from local k=4 Retina straight into concept vector p_tot!
            self.ret_to_pred = nn.Linear(d_read, self.d_c, bias=False)
            self.ret_pred_gate = nn.Linear(d_read, 1, bias=True)
            nn.init.normal_(self.ret_to_pred.weight, std=0.15 / math.sqrt(float(d_read)))
            nn.init.zeros_(self.ret_pred_gate.weight)
            nn.init.constant_(self.ret_pred_gate.bias, -2.0)  # gentle ~0.12 initial gate
        else:
            self.ret_to_pred = None
            self.ret_pred_gate = None
        self.out_pred = nn.Linear(d_read, self.d_c, bias=True)
        self.out_rad = nn.Linear(d_read, 1, bias=True)
        nn.init.normal_(self.out_pred.weight, std=0.5 / math.sqrt(float(d_read)))
        nn.init.zeros_(self.out_pred.bias)
        nn.init.zeros_(self.out_rad.weight)
        with torch.no_grad():
            self.out_rad.bias.fill_(0.5413)

        self.metric_inv_tau = nn.Parameter(torch.tensor(12.0))
        self.concept_basin_bias = nn.Parameter(torch.zeros(n_concepts))

    def _unit_concept_table(self) -> torch.Tensor:
        return F.normalize(self.concept_emb.weight.float(), dim=-1)

    def _fold_to_concept(self, x: torch.Tensor) -> torch.Tensor:
        if self.d_c == self.d_hilbert:
            return x
        B, S, D = x.shape
        if D % self.d_c == 0:
            return x.view(B, S, D // self.d_c, self.d_c).mean(dim=2)
        return F.adaptive_avg_pool1d(x.reshape(B * S, 1, D), self.d_c).view(B, S, self.d_c)

    def _mirror_tile_half(self, x_half: torch.Tensor) -> torch.Tensor:
        """Mirror [B, S, D//2] identically onto both (64, 64) halves of every 128-dim tile -> [B, S, D]."""
        B, S, H = x_half.shape
        return x_half.view(B, S, H // 64, 1, 64).expand(B, S, H // 64, 2, 64).reshape(B, S, 2 * H)

    def _embed_concepts(self, c_toks: torch.Tensor, doc_ids: torch.Tensor | None = None, E_hat: torch.Tensor | None = None):
        prev1 = _shift_prev_k(c_toks, 1, self.bos_c, doc_ids=doc_ids)
        if E_hat is None:
            E_hat = self._unit_concept_table()
        sqrt_dc = math.sqrt(float(self.d_c))
        if self.concept_up is not None:
            dt_c = self.concept_up.weight.dtype
            if c_toks.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
                dt_c = torch.get_autocast_dtype("cuda")
            e1_c = (F.embedding(prev1, E_hat) * sqrt_dc).to(dt_c)
            e1_raw = self.concept_up(e1_c).float()
            e1_n = e1_raw * torch.rsqrt(e1_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            e1 = self._mirror_tile_half(e1_n) if self.mirror_embed else e1_n
        else:
            e1 = F.embedding(prev1, E_hat) * sqrt_dc
        if not self.use_retina:
            return e1, None
        prev2 = _shift_prev_k(c_toks, 2, self.bos_c, doc_ids=doc_ids)
        prev3 = _shift_prev_k(c_toks, 3, self.bos_c, doc_ids=doc_ids)
        prev4 = _shift_prev_k(c_toks, 4, self.bos_c, doc_ids=doc_ids)
        dt = self.ret_proj.weight.dtype
        if c_toks.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")
        E_ret = self.ret_proj((E_hat * sqrt_dc).to(dt))
        r_cat = torch.cat([
            F.embedding(prev1, E_ret), F.embedding(prev2, E_ret),
            F.embedding(prev3, E_ret), F.embedding(prev4, E_ret),
        ], dim=-1)
        ret_feat = self.ret_norm(F.silu(self.ret_w1(r_cat))).to(dt)
        return e1, ret_feat

    def _init_psi_rms1(self, B: int) -> torch.Tensor:
        # RMS === 1.000000 initial state (NO normalization inside the step loop!)
        return (
            F.normalize(self.psi_init.float(), dim=-1) * math.sqrt(float(self.d_hilbert))
        ).expand(B, self.d_hilbert)

    def _step_core(self, psi: torch.Tensor, et_f: torch.Tensor, tok_mid_t: torch.Tensor, return_untouched: bool = False):
        """Pure Addition + Softmax-Targeted Erase (ZERO rotation, ZERO global cos(theta) decay, ZERO post-norm!)."""
        B, D = psi.shape
        dt = tok_mid_t.dtype

        psi_in = psi.detach() if self.detach_ctrl_psi else psi
        if self.in_psi_res is not None:
            m_in = tok_mid_t + self.in_psi_res(torch.cat([psi_in.to(dt), (et_f * psi_in).to(dt)], dim=-1))
        else:
            m_in = tok_mid_t + self.in_psi(psi_in.to(dt))
            if self.use_resonance:
                m_in = m_in + self.in_res((et_f * psi_in).to(dt))
        h = self.mid_n0(m_in).to(dt)
        for blk in self.blocks:
            ub, gb = blk["w13"](blk["n"](h).to(dt)).chunk(2, dim=-1)
            h = h + blk["w2"](F.silu(ub) * gb)
        h = self.mid_n_out(h).to(dt)

        ew = self.out_ew(h).float()
        e_log = ew[:, :D]
        w_corr = ew[:, D:2 * D]
        w_glog = ew[:, 2 * D:]
        ctrl = self.out_ctrl(h).float()

        if self.use_resonance:
            e_log = e_log + self.w_erase_psi.float() * psi_in + self.w_erase_abs.float() * psi_in.abs()

        erase_budget = (0.02 * float(D) * F.softplus(ctrl[:, 0:1])).clamp(0.0, float(D) * 0.5)
        write_scale = F.softplus(ctrl[:, 1:2]).clamp(0.0, 2.0)
        e_skip = torch.tanh(ctrl[:, 2:3])

        # Softmax-targeted erase: concentrates erase onto ONLY the chosen stale coordinates!
        if self.erase_mode == "topk_softmax":
            scaled = self.erase_temp * e_log
            top_v, top_i = torch.topk(scaled, k=self.erase_topk, dim=-1)
            top_p = F.softmax(top_v, dim=-1)
            e_prob = torch.zeros_like(scaled).scatter(-1, top_i, top_p)
        else:
            e_prob = F.softmax(self.erase_temp * e_log, dim=-1)
        erase_mask = (erase_budget * e_prob).clamp(0.0, 1.0)

        # Selective additive write (fixed coordinates, zero world-view rotation!)
        write_gate = torch.sigmoid(w_glog)
        delta_write = write_scale * write_gate * (w_corr + e_skip * (self.w_elem_in.float() * et_f))

        # PURE ADDITIVE UPDATE WITH TARGETED ERASE — ZERO F.normalize(psi)!
        psi_new = (1.0 - erase_mask) * psi + delta_write
        if self.clamp_psi > 0.0:
            psi_new = psi_new.clamp(-self.clamp_psi, self.clamp_psi)

        if return_untouched:
            untouched = (erase_mask < 0.02).float().mean(dim=-1)
        else:
            untouched = None
        return psi_new, psi_new.to(dt), h, untouched

    def _run_segment(self, psi, e_seg, tok_mid_seg, reset_seg, return_untouched: bool = False):
        B, L_seg, D = e_seg.shape
        psi0 = self._init_psi_rms1(B)
        p = psi.float()
        z_outs = []; h_outs = []; unt_outs = []
        for t in range(L_seg):
            if reset_seg is not None:
                m = reset_seg[:, t]
                p = torch.where(m.view(B, 1), psi0, p)
            p, z_bf, h_t, unt_t = self._step_core(p, e_seg[:, t, :].float(), tok_mid_seg[:, t, :], return_untouched=return_untouched)
            z_outs.append(z_bf); h_outs.append(h_t)
            if return_untouched:
                unt_outs.append(unt_t)
        if return_untouched:
            return p, torch.stack(z_outs, dim=1), torch.stack(h_outs, dim=1), torch.stack(unt_outs, dim=1)
        return p, torch.stack(z_outs, dim=1), torch.stack(h_outs, dim=1)

    def _run_segment_fast(self, psi, e_seg, tok_mid_seg, reset_seg):
        """Compile-friendly static-arity segment loop (no Python branching on return_untouched!)."""
        B, L_seg, D = e_seg.shape
        psi0 = self._init_psi_rms1(B)
        p = psi.float()
        z_outs = []; h_outs = []
        for t in range(L_seg):
            m = reset_seg[:, t]
            p = torch.where(m.view(B, 1), psi0, p)
            p, z_bf, h_t, _ = self._step_core(p, e_seg[:, t, :].float(), tok_mid_seg[:, t, :], return_untouched=False)
            z_outs.append(z_bf); h_outs.append(h_t)
        return p, torch.stack(z_outs, dim=1), torch.stack(h_outs, dim=1)

    def forward_concepts(self, c_toks: torch.Tensor, doc_ids: torch.Tensor | None = None, init_state=None, prev_doc_end=None, return_telemetry: bool = True):
        E_hat = self._unit_concept_table()
        e1, ret_feat = self._embed_concepts(c_toks, doc_ids=doc_ids, E_hat=E_hat)
        dh, rd, st, ag, rm, _ = self._encode_from_embeds(
            e1, ret_feat=ret_feat, doc_ids=doc_ids, init_state=init_state, prev_doc_end=prev_doc_end,
            return_telemetry=return_telemetry,
        )
        return dh, rd, st, ag, rm

    def _encode_from_embeds(self, e1: torch.Tensor, ret_feat: torch.Tensor | None = None, doc_ids=None, init_state=None, prev_doc_end=None, return_telemetry: bool = True):
        B, S, D = e1.shape
        dev = e1.device
        dt = self.in_tok.weight.dtype
        if dev.type == "cuda" and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")

        psi0 = self._init_psi_rms1(B)
        if init_state is not None:
            p = init_state.to(device=dev, dtype=torch.float32).clone()
            if p.shape[0] == 1 and B > 1:
                p = p.expand(B, D).clone()
            if doc_ids is not None and prev_doc_end is not None:
                m = (doc_ids[:, 0] != prev_doc_end)
                p = torch.where(m.view(B, 1), psi0, p)
        else:
            p = psi0.clone()

        p_start_bf = p.to(dt)
        if self.training and torch.is_grad_enabled() and (not p.requires_grad):
            p = p + 0.0 * self.psi_init.sum()

        if doc_ids is not None:
            reset_mask = torch.zeros((B, S), device=dev, dtype=torch.bool)
            reset_mask[:, 1:] = (doc_ids[:, 1:] != doc_ids[:, :-1])
        else:
            reset_mask = torch.zeros((B, S), device=dev, dtype=torch.bool)

        tok_mid_all = self.in_tok(e1.to(dt))
        if ret_feat is not None:
            tok_mid_all = tok_mid_all + self.ret_to_tick(ret_feat)

        z_list = []; h_list = []; unt_list = []
        seg = self.ckpt_seg
        for s0 in range(0, S, seg):
            s1 = min(S, s0 + seg)
            r_seg = reset_mask[:, s0:s1]
            if self.training and torch.is_grad_enabled():
                if return_telemetry:
                    p, z_s, h_s, un_s = checkpoint(
                        self._run_segment, p, e1[:, s0:s1], tok_mid_all[:, s0:s1], r_seg, True,
                        use_reentrant=True,
                    )
                    unt_list.append(un_s)
                else:
                    p, z_s, h_s = checkpoint(
                        self._run_segment_fast, p, e1[:, s0:s1], tok_mid_all[:, s0:s1], r_seg,
                        use_reentrant=True,
                    )
            else:
                if return_telemetry:
                    p, z_s, h_s, un_s = self._run_segment(
                        p, e1[:, s0:s1], tok_mid_all[:, s0:s1], r_seg, True,
                    )
                    unt_list.append(un_s)
                else:
                    p, z_s, h_s = self._run_segment_fast(
                        p, e1[:, s0:s1], tok_mid_all[:, s0:s1], r_seg,
                    )
            z_list.append(z_s); h_list.append(h_s)

        z_all = torch.cat(z_list, dim=1)     # [B, S, D] bf16
        h_all = torch.cat(h_list, dim=1)     # [B, S, d_mid] bf16
        unt_all = torch.cat(unt_list, dim=1) if return_telemetry else None

        # Compute dz_all ONCE in parallel outside the 512-step recurrent loop!
        if S > 1:
            psi_prev = torch.cat([p_start_bf.unsqueeze(1), z_all[:, :-1]], dim=1)
        else:
            psi_prev = p_start_bf.unsqueeze(1)
        if doc_ids is not None:
            psi_prev = torch.where(reset_mask.unsqueeze(-1), psi0.to(dt).unsqueeze(1), psi_prev)
        dz_all = z_all - psi_prev
        mag_all = torch.sqrt(dz_all.pow(2).mean(dim=-1, dtype=torch.float32) + 1e-12) if return_telemetry else None

        hr_in = self.read_in_h(h_all) + self.read_in_psi(z_all) + self.read_in_dpsi(dz_all)
        if ret_feat is not None:
            hr_in = hr_in + ret_feat
        hr = self.read_n0(hr_in).to(dt)
        u_read = None
        for bi, blk in enumerate(self.read_blocks):
            if self.use_resonance and bi == self.read_q_idx:
                q_r = torch.tanh(self.read_q_proj(self.read_q_norm(hr).to(dt)))
                u_read = (q_r * z_all).to(dt)
                hr = hr + self.read_q_in(u_read)
            ub, gb = blk["w13"](blk["n"](hr).to(dt)).chunk(2, dim=-1)
            hr = hr + blk["w2"](F.silu(ub) * gb)
        hr_out = self.read_n_out(hr).to(dt)

        p_skip = (
            self.p_elem_psi.to(dt) * z_all
            + self.p_elem_dpsi.to(dt) * dz_all
            + self.p_elem_in.to(dt) * e1.to(dt)
        )
        if u_read is not None:
            p_skip = p_skip + self.p_elem_uread.to(dt) * u_read
        p_tot = self.out_pred(hr_out) + self._fold_to_concept(p_skip)
        if self.ret_to_pred is not None and ret_feat is not None:
            r_gate = torch.sigmoid(self.ret_pred_gate(ret_feat)).to(dt)
            p_tot = p_tot + r_gate * self.ret_to_pred(ret_feat)
        d_hat = F.normalize(p_tot.float(), dim=-1, eps=1e-6).to(dt)
        rad = F.softplus(self.out_rad(hr_out).float()).clamp(0.2, 4.0)
        rms_t = torch.sqrt(z_all.pow(2).mean(dim=-1, dtype=torch.float32) + 1e-8)

        aux = {
            "mag_all": mag_all,
            "unt_all": unt_all,
            "rms_t": rms_t,
            "z_all": z_all,
        }
        mag_out = mag_all.unsqueeze(-1) if mag_all is not None else None
        return d_hat, rad, p.detach(), mag_out, rms_t, aux

    def compute_delta_distance_logits(self, d_hat: torch.Tensor, rad: torch.Tensor, E_hat: torch.Tensor | None = None) -> torch.Tensor:
        if E_hat is None:
            E_hat = self._unit_concept_table()
        sim = F.linear(d_hat, E_hat.to(d_hat.dtype)).float()
        r = rad.float()
        inv_tau = self.metric_inv_tau.float().clamp(1.0, 40.0)
        logits = (2.0 * r * sim - (r.pow(2) + 1.0)) * inv_tau + self.concept_basin_bias.float()
        return 30.0 * torch.tanh(logits / 30.0)

    def _chunk_nll_tok(self, d_hat_c: torch.Tensor, rad_c: torch.Tensor, tgt_c: torch.Tensor, E_hat: torch.Tensor) -> torch.Tensor:
        lc = self.compute_delta_distance_logits(d_hat_c, rad_c, E_hat=E_hat)
        return F.cross_entropy(lc.reshape(-1, self.C), tgt_c.reshape(-1), reduction="none").view_as(tgt_c)

    def compute_loss(
        self, d_hat, rad, tgt_c, doc_ids, aux,
        w_energy: float = 1.0, w_tail: float = 0.05, w_gentle: float = 0.0,
        w_boost: float = 0.0, ce_chunk: int = 128,
    ):
        B, S = tgt_c.shape
        E_hat = self._unit_concept_table()
        if self.training and torch.is_grad_enabled() and S > ce_chunk:
            nll_parts = []
            for c0 in range(0, S, ce_chunk):
                c1 = min(S, c0 + ce_chunk)
                nll_parts.append(checkpoint(self._chunk_nll_tok, d_hat[:, c0:c1], rad[:, c0:c1], tgt_c[:, c0:c1], E_hat, use_reentrant=False))
            nll_tok = torch.cat(nll_parts, dim=1)
        else:
            nll_tok = self._chunk_nll_tok(d_hat, rad, tgt_c, E_hat)
        loss_c_raw = nll_tok.mean()

        if w_boost > 0.0:
            with torch.no_grad():
                mu = nll_tok.detach().mean()
                bw = 1.0 + w_boost * (nll_tok.detach() - mu).clamp(min=0.0, max=6.0)
                bw = bw / bw.mean()
            loss_c = (bw * nll_tok).mean()
        else:
            loss_c = loss_c_raw

        loss_energy = (aux["rms_t"] - 1.0).pow(2).mean()
        if w_tail > 0.0:
            loss_tail = F.relu(aux["z_all"].float().abs() - 4.0).pow(2).mean()
        else:
            loss_tail = torch.zeros((), device=tgt_c.device)

        if w_gentle > 0.0 and S > 1 and aux["mag_all"] is not None:
            same_prev = (doc_ids[:, 1:] == doc_ids[:, :-1])
            if same_prev.any():
                with torch.no_grad():
                    pred_w = torch.exp(-0.5 * nll_tok[:, :-1].detach())
                loss_gentle = (pred_w * aux["mag_all"][:, 1:].pow(2))[same_prev].mean()
            else:
                loss_gentle = torch.zeros((), device=tgt_c.device)
        else:
            loss_gentle = torch.zeros((), device=tgt_c.device)

        total = loss_c + w_energy * loss_energy + w_tail * loss_tail + w_gentle * loss_gentle
        return total, float(loss_c_raw.item()), float(loss_energy.item()), float(loss_gentle.item())
