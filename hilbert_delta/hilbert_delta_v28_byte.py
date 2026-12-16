"""HilbertDelta v28-Byte: Pure O=1 Raw UTF-8 Byte-Level Language Model!

ZERO tokenizer, ZERO subwords, ZERO orthography heads, ZERO attention, ZERO KV cache,
ZERO hard state clamp, ZERO recurrent normalization!
Everything lives inside ONE indivisible O=1 central Hilbert vector:
  Psi_t in (-3, +3)^D   (D=16,384 -> 32.0 KiB bf16 / 64.0 KiB fp32)

Uses the exact v28-A Asymmetric Fast -> Slow Relativistic Triton Scan (PackedScanRelativisticAsym)
plus optional v28-M2 Routed Multi-Lens Multiplicative Query (zero extra recurrent state!).
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

try:
    from hilbert_delta_v14 import RMSNorm
    from hilbert_relativistic_scan import PackedScanRelativisticAsym, reference_packed_relativistic_asym
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hilbert_delta_v14 import RMSNorm
    from hilbert_relativistic_scan import PackedScanRelativisticAsym, reference_packed_relativistic_asym


def _swiglu(x: torch.Tensor) -> torch.Tensor:
    u, g = x.chunk(2, dim=-1)
    return F.silu(u) * g


def _shift_prev1(
    x: torch.Tensor, bos_id: int, doc_ids: torch.Tensor | None = None,
    prev_byte_init: torch.Tensor | None = None, prev_doc_end: torch.Tensor | None = None,
) -> torch.Tensor:
    B, S = x.shape
    prev = torch.empty_like(x)
    if prev_byte_init is not None:
        p0 = prev_byte_init.to(device=x.device, dtype=x.dtype)
        if doc_ids is not None and prev_doc_end is not None:
            p0 = torch.where(doc_ids[:, 0] != prev_doc_end, torch.full_like(p0, bos_id), p0)
        prev[:, 0] = p0
    else:
        prev[:, 0] = bos_id
    prev[:, 1:] = x[:, :-1]
    if doc_ids is not None:
        reset = torch.zeros((B, S), device=x.device, dtype=torch.bool)
        reset[:, 1:] = (doc_ids[:, 1:] != doc_ids[:, :-1])
        prev = torch.where(reset, torch.full_like(prev, bos_id), prev)
    return prev


class HilbertDeltaV28ByteLM(nn.Module):
    """Pure O=1 Raw UTF-8 Byte-Level HilbertDelta (V=256, bos=256, 1 indivisible 16K Hilbert vector)."""

    def __init__(
        self,
        d_hilbert: int = 16384,
        d_byte_emb: int = 512,
        d_det: int = 256,
        d_mid: int = 512,
        d_read: int = 768,
        n_tick_blocks: int = 1,
        n_read_blocks: int = 4,
        auc_horizon: int = 16,
        auc_gamma: float = 0.85,
        moe_query_experts: int = 0,
        moe_query_rank: int = 128,
        packed_warps: int = 1,
    ):
        super().__init__()
        assert d_hilbert % 128 == 0, f"d_hilbert must be divisible by 128, got {d_hilbert}"
        self.V = 256
        self.bos_id = 256
        self.d_hilbert = int(d_hilbert)
        self.d_byte_emb = int(d_byte_emb)
        self.d_det = int(d_det)
        self.d_mid = int(d_mid)
        self.d_read = int(d_read)
        self.n_tick_blocks = int(n_tick_blocks)
        self.n_read_blocks = int(n_read_blocks)
        self.auc_horizon = int(auc_horizon)
        self.auc_gamma = float(auc_gamma)
        self.packed_warps = int(packed_warps)
        self.state_dim = self.d_hilbert

        # 1. Raw byte embeddings lifted into full unit-RMS Hilbert space (computed once on 257 rows!)
        self.byte_emb = nn.Embedding(self.V + 1, self.d_byte_emb)
        nn.init.normal_(self.byte_emb.weight, std=0.04)
        self.emb_up = nn.Linear(self.d_byte_emb, self.d_hilbert, bias=False)
        nn.init.normal_(self.emb_up.weight, std=1.0 / math.sqrt(float(self.d_byte_emb)))

        # Causal per-byte detail & training-corpus byte unigram surprisal (0-leak!)
        self.byte_det_emb = nn.Embedding(self.V + 1, self.d_det)
        nn.init.normal_(self.byte_det_emb.weight, std=0.04)
        self.register_buffer("byte_surp", torch.zeros(self.V + 1, dtype=torch.float32))
        self.surp_to_det = nn.Linear(2, self.d_det, bias=False)
        nn.init.normal_(self.surp_to_det.weight, std=0.05)

        # Learned initial Hilbert state (bounded cleanly to (-3, +3))
        self.psi_init_raw = nn.Parameter(torch.randn(1, self.d_hilbert) * 0.05)

        # 2. Parallel input encoder (1 SwiGLU tick block, identical to v28-A)
        self.in_tok = nn.Linear(self.d_hilbert, self.d_mid, bias=False)
        self.det_in_proj = nn.Linear(self.d_det, self.d_mid, bias=False)
        nn.init.normal_(self.in_tok.weight, std=0.40 / math.sqrt(float(self.d_hilbert)))
        nn.init.normal_(self.det_in_proj.weight, std=0.40 / math.sqrt(float(self.d_det)))
        self.mid_n0 = RMSNorm(self.d_mid)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "n": RMSNorm(self.d_mid),
                "w13": nn.Linear(self.d_mid, 4 * self.d_mid, bias=False),
                "w2": nn.Linear(2 * self.d_mid, self.d_mid, bias=False),
            })
            for _ in range(self.n_tick_blocks)
        ])
        for blk in self.blocks:
            nn.init.normal_(blk["w2"].weight, std=0.02 / math.sqrt(max(1, self.n_tick_blocks)))
        self.mid_n_out = RMSNorm(self.d_mid)

        # 3. v28-A Asymmetric Fast -> Slow Relativistic Drive & Controller (4.5 * D channels!)
        D = self.d_hilbert
        out_drive = 4 * D + (D // 2)
        self.drive = nn.Linear(self.d_mid, out_drive, bias=True)
        self.feedback_raw = nn.Parameter(torch.zeros(D))
        self.w_elem_in = nn.Parameter(torch.full((1, D), 0.85))
        self.w_bind_in = nn.Parameter(torch.full((1, D // 2), 0.35))
        self.rel_abias = nn.Parameter(torch.full((D // 2,), -2.0))
        self.rel_ctrl = nn.Sequential(
            nn.Linear(self.d_det, 64),
            nn.SiLU(),
            nn.Linear(64, 3),
        )
        nn.init.zeros_(self.rel_ctrl[-1].weight)
        nn.init.zeros_(self.rel_ctrl[-1].bias)
        with torch.no_grad():
            w = self.drive.weight
            b = self.drive.bias
            w[0:D].normal_(std=0.6 / math.sqrt(float(self.d_mid)))
            w[D:2 * D].normal_(std=1.2 / math.sqrt(float(self.d_mid)))
            w[2 * D:3 * D].normal_(std=0.5 / math.sqrt(float(self.d_mid)))
            w[3 * D:4 * D].normal_(std=0.35 / math.sqrt(float(self.d_mid)))
            w[4 * D:out_drive].normal_(std=0.35 / math.sqrt(float(self.d_mid)))
            # Timescale-matched Slow/Fast init for byte streams (~3.75x more steps per word than 128K tokens!)
            b_rates = b[0:D].view(D // 128, 2, 64)
            b_rates[:, 0, :].uniform_(-6.5, -1.8)  # slow semantic half: 7..660 bytes half-life
            b_rates[:, 1, :].uniform_(-2.0, 1.2)   # fast morphological/word-composer half: 1..8 bytes
            b[D:out_drive].zero_()

        # 4. Parallel full-width multiplicative readout (exact v28-A geometry!)
        self.in_psi = nn.Linear(D, self.d_mid, bias=False)
        self.in_res = nn.Linear(D, self.d_mid, bias=False)
        nn.init.normal_(self.in_psi.weight, std=0.40 / math.sqrt(float(D)))
        nn.init.normal_(self.in_res.weight, std=0.40 / math.sqrt(float(D)))

        self.read_in_h = nn.Linear(self.d_mid, self.d_read, bias=False)
        self.read_in_psi = nn.Linear(D, self.d_read, bias=False)
        self.read_in_dpsi = nn.Linear(D, self.d_read, bias=False)
        nn.init.normal_(self.read_in_h.weight, std=0.40 / math.sqrt(float(self.d_mid)))
        nn.init.normal_(self.read_in_psi.weight, std=0.40 / math.sqrt(float(D)))
        nn.init.normal_(self.read_in_dpsi.weight, std=0.40 / math.sqrt(float(D)))
        self.read_n0 = RMSNorm(self.d_read)

        self.read_q_idx = self.n_read_blocks // 2
        self.read_q_norm = RMSNorm(self.d_read)
        self.read_q_proj = nn.Linear(self.d_read, D, bias=False)
        self.read_q_in = nn.Linear(D, self.d_read, bias=False)
        nn.init.normal_(self.read_q_proj.weight, std=0.50 / math.sqrt(float(self.d_read)))
        nn.init.normal_(self.read_q_in.weight, std=0.015)
        self.w_q_in = nn.Parameter(torch.full((1, D), 0.25))
        self.w_self_gate = nn.Parameter(torch.full((1, D), 0.15))

        self.moe_query_experts = int(moe_query_experts)
        self.moe_query_rank = int(moe_query_rank)
        if self.moe_query_experts > 0:
            from hilbert_moe import RoutedMultiLensQuery
            self.moe_query = RoutedMultiLensQuery(
                d_read=self.d_read, d_hilbert=D,
                n_lenses=self.moe_query_experts, rank=self.moe_query_rank,
            )
        else:
            self.moe_query = None

        self.read_blocks = nn.ModuleList([
            nn.ModuleDict({
                "n": RMSNorm(self.d_read),
                "w13": nn.Linear(self.d_read, 4 * self.d_read, bias=False),
                "w2": nn.Linear(2 * self.d_read, self.d_read, bias=False),
            })
            for _ in range(self.n_read_blocks)
        ])
        for blk in self.read_blocks:
            nn.init.normal_(blk["w2"].weight, std=0.02 / math.sqrt(max(1, self.n_read_blocks)))
        self.read_n_out = RMSNorm(self.d_read)

        # 5. Exact 256-way Byte Output Head (linear + tied mirror embedding dot!)
        self.out_head = nn.Linear(self.d_read, self.V, bias=False)
        nn.init.normal_(self.out_head.weight, std=0.02)
        self.out_mirror = nn.Linear(self.d_read, self.d_byte_emb, bias=False)
        nn.init.normal_(self.out_mirror.weight, std=0.02)
        self.mirror_scale = nn.Parameter(torch.tensor(0.25))
        self.byte_bias = nn.Parameter(torch.zeros(self.V))

        # 6. Training-Only Multi-Byte AUC-Horizon Head (H future bytes, 0 inference overhead!)
        if self.auc_horizon > 0:
            self.auc_heads = nn.Linear(self.d_read, self.auc_horizon * self.V, bias=True)
            nn.init.normal_(self.auc_heads.weight, std=0.02)
            nn.init.zeros_(self.auc_heads.bias)
            w = torch.tensor([self.auc_gamma ** h for h in range(self.auc_horizon)], dtype=torch.float32)
            self.register_buffer("auc_weights", w / w.sum())
        else:
            self.auc_heads = None
            self.register_buffer("auc_weights", torch.ones(1, dtype=torch.float32))

    def set_byte_prior_and_surprisal(self, byte_freq_np) -> None:
        """Populate causal byte log-prior bias and standardized unigram surprisal from training bytes."""
        import numpy as np
        f = np.asarray(byte_freq_np, dtype=np.float64)
        p = np.ones(self.V, dtype=np.float64)
        n = min(self.V, len(f))
        p[:n] = f[:n] + 1.0
        probs = p / p.sum()
        logp = np.log(probs)
        with torch.no_grad():
            self.byte_bias.copy_(torch.from_numpy((logp - logp.mean()).astype(np.float32)).to(self.byte_bias.device))
            surp = -logp
            mu = float((probs * surp).sum())
            sd = float(math.sqrt(max(1e-6, float((probs * (surp - mu) ** 2).sum()))))
            z = (surp - mu) / sd
            buf = torch.zeros(self.V + 1, dtype=torch.float32, device=self.byte_surp.device)
            buf[:self.V] = torch.from_numpy(z.astype(np.float32)).to(buf.device)
            self.byte_surp.copy_(buf)

    def _init_psi_bounded(self, B: int) -> torch.Tensor:
        raw = self.psi_init_raw.float()
        rms = torch.sqrt(raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        p0 = (raw / rms).expand(B, -1)
        return 3.0 * torch.tanh(p0 / 3.0)

    def _byte_tables(self, dt: torch.dtype):
        E_raw = self.emb_up(self.byte_emb.weight.to(dt))  # [257, D]
        rms = torch.sqrt(E_raw.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        E_hat = (E_raw.float() / rms).to(dt)
        # Exact mathematical equivalence: in_tok(E_hat[prev1]) == in_tok(E_hat)[prev1], saving a full [B*S, D] GEMM!
        tok_mid_table = self.in_tok(E_hat)  # [257, d_mid]
        return E_hat, tok_mid_table

    def forward_encode(
        self,
        x_bytes: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        init_state: torch.Tensor | None = None,
        prev_doc_end: torch.Tensor | None = None,
        prev_byte_init: torch.Tensor | None = None,
        return_telemetry: bool = True,
        return_gates: bool = False,
    ):
        B, S = x_bytes.shape
        dev = x_bytes.device
        dt = self.in_tok.weight.dtype
        if dev.type == "cuda" and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")

        prev1 = _shift_prev1(
            x_bytes, self.bos_id, doc_ids=doc_ids,
            prev_byte_init=prev_byte_init, prev_doc_end=prev_doc_end,
        )
        psi0 = self._init_psi_bounded(B)
        if init_state is not None:
            p = init_state.to(device=dev, dtype=torch.float32).clone()
            if p.shape[0] == 1 and B > 1:
                p = p.expand(B, p.shape[-1]).clone()
            if doc_ids is not None and prev_doc_end is not None:
                m = (doc_ids[:, 0] != prev_doc_end)
                p = torch.where(m.view(B, 1), psi0, p)
        else:
            p = psi0.clone()

        if doc_ids is not None:
            reset_mask = torch.zeros((B, S), device=dev, dtype=torch.bool)
            reset_mask[:, 1:] = (doc_ids[:, 1:] != doc_ids[:, :-1])
        else:
            reset_mask = torch.zeros((B, S), device=dev, dtype=torch.bool)

        E_hat, tok_mid_table = self._byte_tables(dt)
        e1 = E_hat[prev1]  # [B, S, D]
        sz = self.byte_surp[prev1].unsqueeze(-1)
        s_feat = torch.cat([sz, F.relu(sz).pow(2)], dim=-1).to(dt)
        x_det = self.byte_det_emb(prev1).to(dt) + self.surp_to_det(s_feat)

        tok_mid = tok_mid_table[prev1] + self.det_in_proj(x_det)
        h = self.mid_n0(tok_mid).to(dt)
        for blk in self.blocks:
            h = h + blk["w2"](_swiglu(blk["w13"](blk["n"](h).to(dt))))
        h = self.mid_n_out(h).to(dt)

        drive = self.drive(h)
        feedback = 0.95 * torch.tanh(self.feedback_raw.float())
        ctrl3 = self.rel_ctrl(x_det).float().clamp(-6.0, 6.0)

        if e1.is_cuda:
            states = PackedScanRelativisticAsym.apply(
                drive, e1, ctrl3, self.w_elem_in, self.w_bind_in, self.rel_abias,
                feedback, p, psi0, reset_mask, max(1, self.packed_warps),
            )
        else:
            states = reference_packed_relativistic_asym(
                drive, e1, ctrl3, self.w_elem_in, self.w_bind_in, self.rel_abias,
                feedback, p, psi0, reset_mask,
            )
        p_end = states[:, -1].detach()

        prev = torch.cat((p[:, None, :], states[:, :-1, :]), dim=1)
        if doc_ids is not None:
            prev = torch.where(reset_mask.unsqueeze(-1), psi0[:, None, :], prev)
        change = states - prev
        z_all = states.to(dt)
        dz_all = change.to(dt)
        prev_dt = prev.to(dt)
        h_res = (prev_dt * e1).to(dt)

        h_ctx = h + self.in_psi(prev_dt) + self.in_res(h_res)
        hr_in = self.read_in_h(h_ctx) + self.read_in_psi(z_all) + self.read_in_dpsi(dz_all)
        hr = self.read_n0(hr_in).to(dt)

        moe_bal = None
        moe_usage = None
        D = self.d_hilbert
        for bi, blk in enumerate(self.read_blocks):
            if bi == self.read_q_idx:
                hr_qn = self.read_q_norm(hr).to(dt)
                q_lin = self.read_q_proj(hr_qn)
                if self.moe_query is not None:
                    q_ml, moe_bal, moe_usage = self.moe_query(hr_qn)
                    q_lin = q_lin + q_ml
                q_r = torch.tanh(q_lin + self.w_q_in.to(dt) * e1)
                u_read = (q_r * z_all).to(dt)
                z_swap = torch.flip(z_all.view(B, S, D // 128, 2, 64), dims=(3,)).reshape(B, S, D)
                u_self = (z_all * z_swap).to(dt)
                u_bind = (u_read + self.w_self_gate.to(dt) * u_self).to(dt)
                hr = hr + self.read_q_in(u_bind)
            hr = hr + blk["w2"](_swiglu(blk["w13"](blk["n"](hr).to(dt))))
        hr_out = self.read_n_out(hr).to(dt)

        # 256-way byte logits (direct + mirror byte-embedding geometry)
        b_emb_norm = F.normalize(self.byte_emb.weight[:self.V].float(), dim=-1).to(dt)
        m_vec = self.out_mirror(hr_out)
        logits = self.out_head(hr_out).float() + self.mirror_scale.float() * F.linear(m_vec, b_emb_norm).float() + self.byte_bias.float()

        telemetry = {}
        if return_telemetry:
            with torch.no_grad():
                rms_val = torch.sqrt(states.pow(2).mean(dim=-1) + 1e-8)
                move_val = torch.sqrt(change.pow(2).mean(dim=-1) + 1e-8)
                rates_v = drive[..., :D].float().view(B, S, D // 128, 2, 64)
                g_slow = torch.sigmoid(rates_v[:, :, :, 0, :] + ctrl3[..., 0:1].unsqueeze(-1))
                g_fast = torch.sigmoid(rates_v[:, :, :, 1, :] + ctrl3[..., 1:2].unsqueeze(-1))
                a_bind = torch.sigmoid(self.rel_abias.float().view(1, 1, D // 128, 64) + ctrl3[..., 2:3].unsqueeze(-1))
                telemetry = {
                    "rms": float(rms_val.mean().item()),
                    "rms_max": float(rms_val.max().item()),
                    "move": float(move_val.mean().item()),
                    "g_slow": float(g_slow.mean().item()),
                    "g_fast": float(g_fast.mean().item()),
                    "a_bind": float(a_bind.mean().item()),
                }
                if moe_bal is not None:
                    telemetry["moe_bal"] = float(moe_bal.detach().item())
                    telemetry["moe_usage"] = [round(float(u), 3) for u in moe_usage.detach().cpu().tolist()]
                if return_gates:
                    telemetry["g_slow_tok"] = g_slow.mean(dim=(-2, -1))   # [B, S]
                    telemetry["g_fast_tok"] = g_fast.mean(dim=(-2, -1))   # [B, S]
                    telemetry["a_bind_tok"] = a_bind.mean(dim=(-2, -1))   # [B, S]
                    telemetry["move_tok"] = move_val                      # [B, S]

        return logits, hr_out, p_end, moe_bal, telemetry

    def forward_loss(
        self,
        x_bytes: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        init_state: torch.Tensor | None = None,
        prev_doc_end: torch.Tensor | None = None,
        w_auc: float = 0.25,
        w_moe_bal: float = 0.01,
        return_telemetry: bool = True,
    ):
        logits, hr_out, p_end, moe_bal, telemetry = self.forward_encode(
            x_bytes, doc_ids=doc_ids, init_state=init_state, prev_doc_end=prev_doc_end,
            return_telemetry=return_telemetry,
        )
        B, S = x_bytes.shape
        loss_byte = F.cross_entropy(logits.reshape(-1, self.V), x_bytes.reshape(-1))
        loss = loss_byte
        loss_auc_val = 0.0

        if self.training and self.auc_heads is not None and w_auc > 0.0 and S > self.auc_horizon:
            H = self.auc_horizon
            auc_logits = self.auc_heads(hr_out).float().view(B, S, H, self.V)
            auc_sum = logits.new_zeros(())
            for h in range(H):
                shift = h + 1
                if shift >= S:
                    break
                pred_h = auc_logits[:, :-shift, h, :]
                tgt_h = x_bytes[:, shift:]
                if doc_ids is not None:
                    valid = (doc_ids[:, :-shift] == doc_ids[:, shift:])
                    if not bool(valid.any()):
                        continue
                    ce_h = F.cross_entropy(pred_h.reshape(-1, self.V), tgt_h.reshape(-1), reduction="none").view(B, S - shift)
                    lh = (ce_h * valid.float()).sum() / valid.float().sum().clamp_min(1.0)
                else:
                    lh = F.cross_entropy(pred_h.reshape(-1, self.V), tgt_h.reshape(-1))
                auc_sum = auc_sum + self.auc_weights[h] * lh
            loss = loss + float(w_auc) * auc_sum
            loss_auc_val = float(auc_sum.detach().item())

        if self.training and moe_bal is not None and w_moe_bal > 0.0:
            loss = loss + float(w_moe_bal) * moe_bal

        telemetry["loss_byte"] = float(loss_byte.detach().item())
        telemetry["bpb_train"] = float(loss_byte.detach().item() / math.log(2.0))
        telemetry["loss_auc"] = loss_auc_val
        return loss, p_end, telemetry
