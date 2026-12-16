"""HilbertDelta v14.3-128K: Exact Lossless 128K Bridge on ONE Indivisible Pure O=1 8.0 KB Vector!

ZERO OCTAVES. ZERO REGISTERS. ZERO ROTATION. ZERO HARD NORMALIZATION. ZERO MoE. ZERO ATTENTION.
  - State: LITERALLY ONE indivisible 8.0 KB (4,096 floats, O === 1) fixed-coordinate vector Psi_t!
  - Update law: Softmax-Targeted Erase + Pure Additive Write + Soft Energy Homeostasis (RMS -> 1.0).
  - Read/Match: Multiplicative Resonance (e_t * Psi_{t-1} on input, query(h) * Psi_t on 4-block parallel readout)
                + direct |Psi| awareness in erase_logits + zero-memory k=4 causal local syntactic Retina.
  - Leaf-Aware Hilbert Injection: projects exact 128K leaf + 6-ortho detail into R^4096 so Psi_t and e_t * Psi_{t-1}
                natively encode exact 128K identifiers/tokens with ZERO extra state bytes!
  - Exact Lossless Factorization (sum_{leaf, ortho} P === 1.000000):
      P(leaf_128k, ortho_6 | Psi_t) =
          P(concept_8k | d_hat_t, rad_t)
        * P(leaf | concept_8k, h_det_t, prev_det_t)
        * P(ortho_6 | leaf, h_det_t, prev_det_t)
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

try:
    from utils import RMSNorm
    from ward_cluster_lm import WardClusterLM, _shift_prev_k
    from hilbert_delta_v14 import HilbertDeltaV14LM
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "kintoken" / "model"))
    from utils import RMSNorm
    from ward_cluster_lm import WardClusterLM, _shift_prev_k
    from hilbert_delta_v14 import HilbertDeltaV14LM


class HilbertDeltaV14_128KLM(nn.Module):
    """Exact Lossless 128K LM powered by ONE indivisible pure O=1 8.0 KB HilbertDelta v14.3 vector!"""

    def __init__(
        self,
        io_lm: WardClusterLM,
        d_hilbert: int = 4096,
        d_concept_emb: int = 0,
        mirror_embed: bool = False,
        d_mid: int = 768,
        d_read: int = 1024,
        n_tick_blocks: int = 3,
        n_read_blocks: int = 4,
        erase_temp: float = 4.0,
        use_retina: bool = True,
        use_resonance: bool = True,
        use_ret_pred_gate: bool = False,
        fuse_step: bool = False,
        clamp_psi: float = 12.0,
        use_struct_probe: bool = False,
        auc_horizon: int = 1,
        leaf_holo: bool = True,
        ckpt_seg: int = 8,
    ):
        super().__init__()
        self.io = io_lm
        self.d_model = int(io_lm.d_model)
        self.d_hilbert = d_hilbert
        self.mirror_embed = bool(mirror_embed)
        self.n_octaves = 1  # Strictly O === 1 indivisible fixed-coordinate vector!
        self.leaf_holo = leaf_holo
        self.auc_horizon = max(1, int(auc_horizon))

        bos_c = int(io_lm.leaf_to_concept[io_lm.bos_id].item())
        n_c = max(int(io_lm.C), int(io_lm.leaf_to_concept.max().item()) + 1)
        self.core = HilbertDeltaV14LM(
            n_concepts=n_c,
            bos_concept_id=bos_c,
            d_hilbert=d_hilbert,
            d_concept_emb=d_concept_emb,
            mirror_embed=mirror_embed,
            d_mid=d_mid,
            d_read=d_read,
            n_tick_blocks=n_tick_blocks,
            n_read_blocks=n_read_blocks,
            erase_temp=erase_temp,
            erase_mode="softmax",
            use_retina=use_retina,
            use_resonance=use_resonance,
            use_ret_pred_gate=use_ret_pred_gate,
            fuse_step=fuse_step,
            clamp_psi=clamp_psi,
            ckpt_seg=ckpt_seg,
        )

        # Inject causal 128K leaf + 6-ortho detail of prev1 into tick (ZERO extra state bytes!)
        self.det_in_proj = nn.Linear(self.d_model, d_mid, bias=False)
        nn.init.normal_(self.det_in_proj.weight, std=0.02)

        if leaf_holo:
            l_out = (d_hilbert // 2) if self.mirror_embed else d_hilbert
            self.leaf_to_hilbert = nn.Linear(self.d_model, l_out, bias=False)
            nn.init.normal_(self.leaf_to_hilbert.weight, std=0.35 / math.sqrt(float(self.d_model)))
            self.leaf_holo_scale = nn.Parameter(torch.tensor(0.35))
        else:
            self.leaf_to_hilbert = None
            self.leaf_holo_scale = None

        # Rich 128K leaf + 6-ortho detail decoder combining concept-space d_hat AND 4-block resonance hr_out!
        d_c = self.core.d_c
        self.delta_to_det = nn.Linear(d_c, self.d_model, bias=False)
        self.hr_to_det = nn.Linear(d_read, self.d_model, bias=False)
        self.det_out_norm = RMSNorm(self.d_model)
        nn.init.normal_(self.delta_to_det.weight, std=0.45 / math.sqrt(float(d_c)))
        nn.init.normal_(self.hr_to_det.weight, std=0.45 / math.sqrt(float(d_read)))

        # Optional TRAINING-ONLY Decaying Multi-Token Horizon ("Area Under the Curve" / AUC-Horizon) Heads!
        # Predicts concepts at t+1 .. t+(H-1) from hr_out during training ONLY (0 inference cost, 0 extra state!).
        if self.auc_horizon > 1:
            self.auc_preds = nn.ModuleList([nn.Linear(d_read, d_c, bias=True) for _ in range(self.auc_horizon - 1)])
            self.auc_rads = nn.ModuleList([nn.Linear(d_read, 1, bias=True) for _ in range(self.auc_horizon - 1)])
            for p_hd, r_hd in zip(self.auc_preds, self.auc_rads):
                nn.init.normal_(p_hd.weight, std=0.5 / math.sqrt(float(d_read)))
                nn.init.zeros_(p_hd.bias)
                nn.init.zeros_(r_hd.weight)
                with torch.no_grad():
                    r_hd.bias.fill_(0.5413)
        else:
            self.auc_preds = None
            self.auc_rads = None

        # Optional TRAINING-ONLY linear structural probe directly on Psi_t (deleted after training -> ZERO inference cost!)
        self.use_struct_probe = bool(use_struct_probe)
        if self.use_struct_probe:
            self.struct_probe_depth = nn.Linear(d_hilbert, 4, bias=True)  # P in R^{4 x D}: [brace, paren, brack, indent]/4
            self.struct_probe_top1 = nn.Linear(d_hilbert, 4, bias=True)   # innermost unmatched opener {none, '{', '(', '['}
            self.struct_probe_top2 = nn.Linear(d_hilbert, 4, bias=True)   # 2nd unmatched opener {none, '{', '(', '['}
            self.struct_probe_str = nn.Linear(d_hilbert, 1, bias=True)    # inside string literal {0, 1}
            for head in (self.struct_probe_depth, self.struct_probe_top1, self.struct_probe_top2, self.struct_probe_str):
                nn.init.normal_(head.weight, std=0.25 / math.sqrt(float(d_hilbert)))
                nn.init.zeros_(head.bias)
        else:
            self.struct_probe_depth = None
            self.struct_probe_top1 = None
            self.struct_probe_top2 = None
            self.struct_probe_str = None

        # Freeze unused io concept tables (Core Concept emb & readout live natively in R^4096 inside self.core!)
        for nm in ("emb_concept", "lm_head_c"):
            mod = getattr(self.io, nm, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(False)

    def _detail_features(self, toks: torch.Tensor, doc_ids=None, modes=None):
        """Causal 128K leaf + 6-ortho detail embedding of prev1 (ZERO leakage!)."""
        io = self.io
        prev1 = _shift_prev_k(toks, 1, io.bos_id, doc_ids=doc_ids)
        dt = self.det_in_proj.weight.dtype
        if toks.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")
        raw1 = io._leaf_raw_feats(prev1, dt)
        u1, g1 = io.in_det_w13(raw1).chunk(2, dim=-1)
        det1 = io.in_det_norm(io.in_det_w2(F.silu(u1) * g1))
        x_det = det1 * io.in_det_gate.to(dt)
        if io.emb_tok_id is not None:
            x_det = x_det + io.emb_tok_up(io.emb_tok_id(prev1).to(dt))
        elif io.emb_tok_low is not None:
            x_det = x_det + io.emb_tok_up(io.emb_tok_low(prev1).to(dt))
        prev_m = _shift_prev_k(modes, 1, 6, doc_ids=doc_ids) if (io.use_ortho and modes is not None) else None
        if prev_m is not None:
            x_det = x_det + io.emb_ortho(prev_m).to(dt)
        prev_det = io.prev_det_proj(det1)
        if prev_m is not None:
            prev_det = prev_det + io.prev_mode_det(prev_m).to(dt)
        return x_det, prev_det

    def _embed_128k(self, toks: torch.Tensor, doc_ids=None, modes=None, E_hat: torch.Tensor | None = None):
        c_toks = self.io.leaf_to_concept[toks]
        x_det, prev_det = self._detail_features(toks, doc_ids=doc_ids, modes=modes)
        e1, ret_feat = self.core._embed_concepts(c_toks, doc_ids=doc_ids, E_hat=E_hat)
        if self.leaf_holo:
            g = self.leaf_holo_scale.float().clamp(0.0, 2.0)
            d1_raw = self.leaf_to_hilbert(x_det).float() * g
            d1 = self.core._mirror_tile_half(d1_raw) if self.mirror_embed else d1_raw
            v = e1 + d1
            e1 = v * torch.rsqrt(v.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return e1, ret_feat, x_det, prev_det

    def encode_128k(self, toks: torch.Tensor, doc_ids=None, modes=None, init_state=None, prev_doc_end=None, return_telemetry: bool = True):
        E_hat = self.core._unit_concept_table()
        e1, ret_feat, x_det, prev_det = self._embed_128k(toks, doc_ids=doc_ids, modes=modes, E_hat=E_hat)
        return self._encode_from_embeds(
            e1, ret_feat, x_det, prev_det, doc_ids=doc_ids, init_state=init_state,
            prev_doc_end=prev_doc_end, return_telemetry=return_telemetry,
        )

    def _encode_from_embeds(
        self, e1, ret_feat, x_det, prev_det, doc_ids=None, init_state=None, prev_doc_end=None,
        return_telemetry: bool = True,
    ):
        core = self.core
        B, S, D = e1.shape
        dev = e1.device
        dt = core.in_tok.weight.dtype
        if dev.type == "cuda" and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")

        psi0 = core._init_psi_rms1(B)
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
            p = p + 0.0 * core.psi_init.sum()

        if doc_ids is not None:
            reset_mask = torch.zeros((B, S), device=dev, dtype=torch.bool)
            reset_mask[:, 1:] = (doc_ids[:, 1:] != doc_ids[:, :-1])
        else:
            reset_mask = torch.zeros((B, S), device=dev, dtype=torch.bool)

        tok_mid_all = core.in_tok(e1.to(dt)) + self.det_in_proj(x_det.to(dt))
        if ret_feat is not None:
            tok_mid_all = tok_mid_all + core.ret_to_tick(ret_feat)

        z_list = []; h_list = []; unt_list = []
        seg = core.ckpt_seg
        for s0 in range(0, S, seg):
            s1 = min(S, s0 + seg)
            r_seg = reset_mask[:, s0:s1]
            if self.training and torch.is_grad_enabled():
                if return_telemetry:
                    p, z_s, h_s, un_s = checkpoint(
                        core._run_segment, p, e1[:, s0:s1], tok_mid_all[:, s0:s1], r_seg, True,
                        use_reentrant=True,
                    )
                    unt_list.append(un_s)
                else:
                    p, z_s, h_s = checkpoint(
                        core._run_segment_fast, p, e1[:, s0:s1], tok_mid_all[:, s0:s1], r_seg,
                        use_reentrant=True,
                    )
            else:
                if return_telemetry:
                    p, z_s, h_s, un_s = core._run_segment(
                        p, e1[:, s0:s1], tok_mid_all[:, s0:s1], r_seg, True,
                    )
                    unt_list.append(un_s)
                else:
                    p, z_s, h_s = core._run_segment_fast(
                        p, e1[:, s0:s1], tok_mid_all[:, s0:s1], r_seg,
                    )
            z_list.append(z_s); h_list.append(h_s)

        z_all = torch.cat(z_list, dim=1)
        h_all = torch.cat(h_list, dim=1)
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

        hr_in = core.read_in_h(h_all) + core.read_in_psi(z_all) + core.read_in_dpsi(dz_all)
        if ret_feat is not None:
            hr_in = hr_in + ret_feat
        hr = core.read_n0(hr_in).to(dt)
        u_read = None
        for bi, blk in enumerate(core.read_blocks):
            if core.use_resonance and bi == core.read_q_idx:
                q_r = torch.tanh(core.read_q_proj(core.read_q_norm(hr).to(dt)))
                u_read = (q_r * z_all).to(dt)
                hr = hr + core.read_q_in(u_read)
            ub, gb = blk["w13"](blk["n"](hr).to(dt)).chunk(2, dim=-1)
            hr = hr + blk["w2"](F.silu(ub) * gb)
        hr_out = core.read_n_out(hr).to(dt)

        p_skip = (
            core.p_elem_psi.to(dt) * z_all
            + core.p_elem_dpsi.to(dt) * dz_all
            + core.p_elem_in.to(dt) * e1.to(dt)
        )
        if u_read is not None:
            p_skip = p_skip + core.p_elem_uread.to(dt) * u_read
        p_tot = core.out_pred(hr_out) + core._fold_to_concept(p_skip)
        if core.ret_to_pred is not None and ret_feat is not None:
            r_gate = torch.sigmoid(core.ret_pred_gate(ret_feat)).to(dt)
            p_tot = p_tot + r_gate * core.ret_to_pred(ret_feat)
        d_hat = F.normalize(p_tot.float(), dim=-1, eps=1e-6).to(dt)
        rad = F.softplus(core.out_rad(hr_out).float()).clamp(0.2, 4.0)
        rms_t = torch.sqrt(z_all.pow(2).mean(dim=-1, dtype=torch.float32) + 1e-8)

        # Decode 128K detail state from concept-space d_hat + 4-block resonance hr_out + causal prev1 x_det!
        h_det = self.det_out_norm(
            self.delta_to_det((d_hat * rad.to(dt))) + self.hr_to_det(hr_out) + x_det.to(dt)
        )
        aux = {
            "unt_all": unt_all,
            "rms_t": rms_t,
            "z_all": z_all,
            "dz_all": dz_all,
            "hr_out": hr_out if (self.auc_horizon > 1 and self.training) else None,
        }
        mag_out = mag_all.unsqueeze(-1) if mag_all is not None else None
        return d_hat, rad, h_det, prev_det, p.detach(), mag_out, rms_t, aux

    def _chunk_c_loss_sum(self, d_hat_c: torch.Tensor, rad_c: torch.Tensor, tgt_c: torch.Tensor, E_hat: torch.Tensor) -> torch.Tensor:
        lc = self.core.compute_delta_distance_logits(d_hat_c, rad_c, E_hat=E_hat)[..., :self.io.C]
        return F.cross_entropy(lc.reshape(-1, self.io.C), tgt_c.reshape(-1), reduction="sum")

    def _auc_offset_nll(self, hr_sub: torch.Tensor, tgt_sub: torch.Tensor, same_mask: torch.Tensor | None, E_hat_det: torch.Tensor, idx: int) -> torch.Tensor:
        dt = hr_sub.dtype
        p_k = self.auc_preds[idx](hr_sub)
        d_hat_k = F.normalize(p_k.float(), dim=-1, eps=1e-6).to(dt)
        rad_k = F.softplus(self.auc_rads[idx](hr_sub).float()).clamp(0.2, 4.0)
        if getattr(self, "fast_ce", False) and d_hat_k.is_cuda:
            from hilbert_distance_ce import concept_nll
            nll_k = concept_nll(self.core, d_hat_k, rad_k, tgt_sub, E_hat_det, self.io.C)
        else:
            lc_k = self.core.compute_delta_distance_logits(d_hat_k, rad_k, E_hat=E_hat_det)[..., :self.io.C]
            nll_k = F.cross_entropy(lc_k.reshape(-1, self.io.C), tgt_sub.reshape(-1), reduction="none").view_as(tgt_sub)
        if same_mask is not None:
            m = same_mask.float()
            return (nll_k * m).sum() / (m.sum() + 1e-6)
        return nll_k.mean()

    def loss_128k(
        self, d_hat, rad, h_det, prev_det, toks, doc_ids, modes, aux,
        w_energy: float = 1.0, w_tail: float = 0.0, ce_chunk: int = 128, E_hat: torch.Tensor | None = None,
        struct_targets: dict | None = None, w_struct: float = 0.0, w_conserve: float = 0.0,
        w_auc: float = 0.0, auc_decay: float = 0.6,
        w_curve: float = 0.0, curve_horizon: int = 0, curve_anchors: int = 8, curve_decay: float = 0.8,
        w_aux_vel: float = 0.0, w_moe_bal: float = 0.0,
    ):
        io = self.io
        B, S, _ = h_det.shape
        tgt_c = io.leaf_to_concept[toks]
        if E_hat is None:
            E_hat = self.core._unit_concept_table()
        if getattr(self, "fast_ce", False) and d_hat.is_cuda:
            from hilbert_distance_ce import concept_nll
            loss_c = concept_nll(self.core, d_hat, rad, tgt_c, E_hat, io.C).sum()
        elif self.training and torch.is_grad_enabled() and S > ce_chunk:
            loss_c = torch.zeros((), device=toks.device, dtype=torch.float32)
            for c0 in range(0, S, ce_chunk):
                c1 = min(S, c0 + ce_chunk)
                loss_c = loss_c + checkpoint(
                    self._chunk_c_loss_sum, d_hat[:, c0:c1], rad[:, c0:c1], tgt_c[:, c0:c1], E_hat,
                    use_reentrant=False,
                )
        else:
            loss_c = self._chunk_c_loss_sum(d_hat, rad, tgt_c, E_hat)
        loss_d, _ = io.compute_cluster_leaf_loss(h_det, prev_det, None, toks, doc_ids=doc_ids, copy_cache=None)
        loss_o, _ = io.compute_ortho_loss(h_det, prev_det, toks, modes)
        loss_tok = (loss_c + loss_d + loss_o) / float(B * S)
        loss_en = (aux["rms_t"] - 1.0).pow(2).mean()
        tot = loss_tok + w_energy * loss_en
        if w_tail > 0.0:
            loss_tail = F.relu(aux["z_all"].float().abs() - 6.0).pow(2).mean()
            tot = tot + w_tail * loss_tail

        loss_st_val = torch.zeros((), device=toks.device, dtype=torch.float32)
        loss_co_val = torch.zeros((), device=toks.device, dtype=torch.float32)
        if (
            struct_targets is not None
            and self.struct_probe_depth is not None
            and (w_struct > 0.0 or w_conserve > 0.0)
        ):
            act = struct_targets["row_mask"] > 0.5
            if act.any():
                z_act = aux["z_all"][act].float()
                s_cont = struct_targets["s_cont"][act]
                if w_struct > 0.0:
                    pred_d = self.struct_probe_depth(z_act)
                    l_depth = (pred_d - s_cont).pow(2).mean()
                    l_top1 = F.cross_entropy(self.struct_probe_top1(z_act).reshape(-1, 4), struct_targets["top1"][act].reshape(-1))
                    l_top2 = F.cross_entropy(self.struct_probe_top2(z_act).reshape(-1, 4), struct_targets["top2"][act].reshape(-1))
                    l_str = F.binary_cross_entropy_with_logits(self.struct_probe_str(z_act).squeeze(-1), struct_targets["in_str"][act])
                    loss_st_val = l_depth + 0.5 * l_top1 + 0.25 * l_top2 + 0.25 * l_str
                    tot = tot + w_struct * loss_st_val
                if w_conserve > 0.0 and S > 1:
                    dz_act = aux["dz_all"][act, 1:].float()
                    d_s = s_cont[:, 1:] - s_cont[:, :-1]
                    sp_mask = struct_targets["same_prev"][act, 1:].unsqueeze(-1)
                    # Detach P so L_conserve CANNOT shrink P; 100% of gradient shapes erase/write dynamics!
                    P_det = self.struct_probe_depth.weight.float().detach()
                    d_proj = F.linear(dz_act, P_det)
                    w_tr = 1.0 + 3.0 * (d_s.abs() > 1e-4).float()
                    loss_co_val = ((d_proj - d_s).pow(2) * w_tr * sp_mask).sum() / (sp_mask.sum() * 4.0 + 1e-6)
                    tot = tot + w_conserve * loss_co_val

        loss_auc_val = torch.zeros((), device=toks.device, dtype=torch.float32)
        hr_out = aux.get("hr_out")
        if w_auc > 0.0 and self.auc_preds is not None and hr_out is not None and S > 1:
            H_eff = min(self.auc_horizon, S)
            raw_ws = [float(auc_decay) ** k for k in range(1, H_eff)]
            w_sum = sum(raw_ws)
            E_hat_det = E_hat.detach()
            for idx, k in enumerate(range(1, H_eff)):
                same_k = (doc_ids[:, k:] == doc_ids[:, :-k]) if doc_ids is not None else None
                if same_k is not None and (not same_k.any()):
                    continue
                if self.training and torch.is_grad_enabled():
                    nk = checkpoint(
                        self._auc_offset_nll, hr_out[:, :-k], tgt_c[:, k:], same_k, E_hat_det, idx,
                        use_reentrant=False,
                    )
                else:
                    nk = self._auc_offset_nll(hr_out[:, :-k], tgt_c[:, k:], same_k, E_hat_det, idx)
                loss_auc_val = loss_auc_val + (raw_ws[idx] / w_sum) * nk
            tot = tot + w_auc * loss_auc_val

        loss_curve_val = torch.zeros((), device=toks.device, dtype=torch.float32)
        st_fp32 = aux.get("states_fp32")
        if w_curve > 0.0 and curve_horizon > 0 and st_fp32 is not None and hasattr(self, "compute_blind_curve_loss"):
            loss_curve_val = self.compute_blind_curve_loss(
                st_fp32, d_hat, doc_ids,
                horizon=curve_horizon, n_anchors=curve_anchors, decay=curve_decay,
            )
            tot = tot + w_curve * loss_curve_val

        loss_aux_vel_val = torch.zeros((), device=toks.device, dtype=torch.float32)
        v_aux = aux.get("aux_vel")
        if w_aux_vel > 0.0 and v_aux is not None and getattr(self, "aux_vel_pred", None) is not None:
            dt_v = v_aux.dtype
            E_hat_det = E_hat.detach()
            d_hat_v = F.normalize(self.aux_vel_pred(v_aux).float(), dim=-1, eps=1e-6).to(dt_v)
            rad_v = F.softplus(self.aux_vel_rad(v_aux).float()).clamp(0.2, 4.0)
            if getattr(self, "fast_ce", False) and d_hat_v.is_cuda:
                from hilbert_distance_ce import concept_nll
                loss_aux_vel_val = concept_nll(self.core, d_hat_v, rad_v, tgt_c, E_hat_det, io.C).mean()
            else:
                lc_v = self.core.compute_delta_distance_logits(d_hat_v, rad_v, E_hat=E_hat_det)[..., :io.C]
                loss_aux_vel_val = F.cross_entropy(lc_v.reshape(-1, io.C), tgt_c.reshape(-1))
            tot = tot + w_aux_vel * loss_aux_vel_val

        loss_moe_val = torch.zeros((), device=toks.device, dtype=torch.float32)
        moe_bal = aux.get("moe_bal")
        if w_moe_bal > 0.0 and moe_bal is not None:
            loss_moe_val = moe_bal.float()
            tot = tot + w_moe_bal * loss_moe_val

        aux["loss_struct"] = loss_st_val.detach()
        aux["loss_conserve"] = loss_co_val.detach()
        aux["loss_auc"] = loss_auc_val.detach()
        aux["loss_curve"] = loss_curve_val.detach()
        aux["loss_aux_vel"] = loss_aux_vel_val.detach()
        aux["loss_moe_bal"] = loss_moe_val.detach()
        return tot, loss_tok.detach(), (loss_c / float(B * S)).detach(), loss_en.detach()
