# HilbertDelta

**Pure $O(1)$ Sequence Modeling Inside One Indivisible Finite-Dimensional Vector.**

HilbertDelta investigates a deliberately radical architectural question: how much language modeling, long-range recall, structural tracking, and associative memory can emerge inside **one single fixed-size recurrent vector** $\Psi_t \in \mathbb{R}^{16,384}$ (**`32 KiB` in BF16 / `64 KiB` in FP32** across the entire model) — with:

- **Zero attention heads** and **zero KV cache**
- **Zero $d \times d$ per-layer associative matrix states**
- **Zero hard state clamps** and **zero recurrent normalization**
- **Exact $O(1)$ persistent memory** regardless of sequence length
- **Custom fused Triton forward/backward kernels**

---

## Core Architectural Principles

1. **Asymmetric `Fast → Slow` Relativistic Superposition (`v28-A`)** — Each 128-coordinate tile splits into 64 Slow long-term coordinates and 64 Fast working-memory coordinates. Causal intervention probes ([docs/hilbert_mechanisms.md](docs/hilbert_mechanisms.md)) revealed that information flows overwhelmingly one way (`Fast → Slow` ablation costs `+0.9550 bpt` vs `Slow → Fast` `+0.0074 bpt`). Dropping the reverse loop yields cleaner Jacobians, lower VRAM, and higher throughput in [hilbert_delta/hilbert_relativistic_scan.py](hilbert_delta/hilbert_relativistic_scan.py).
2. **Prime/Fibonacci Ring-Buffer Sparse Expander Bridges (`FibRing`)** — Instead of dense $D \times d$ projections into the 16K state (`142.6M` bridge parameters), [hilbert_delta/hilbert_fibring.py](hilbert_delta/hilbert_fibring.py) maps 64-float cache-line half-tiles through bijective Golden-Ratio prime strides (`50/50` exact Slow/Fast balance, full-coverage return stride `127`, inverse-gather fast backward). Zero-overlap `2×` sparsity (`G=2, O=1`, `50%` density) cuts bridge parameters `2.43×` while keeping the **full 16,384-coordinate state** — enabling a **`120.07M`** model to **beat the `188.42M` dense baseline**.
3. **Query-First Asymmetric Readout (`StrongQ`)** — Reallocating readout MLP width *before* the multiplicative state query $q_r \odot \Psi_t$ (`76%` pre-query / `24%` post-query) at **zero additional parameters** improves compression, rare-token recall (breaking `+4.05 bpt` saved on 25M tokens), long-distance stack-matched brackets, predictive mutual information, and `.mind` state transplant.
4. **Pure $O(1)$ Routed Multi-Lens Query & Readout MoE (`v28-M1/M2/M3`)** — [hilbert_delta/hilbert_moe.py](hilbert_delta/hilbert_moe.py) adds routed query lenses and fine-grained readout experts over the *same* single 16K vector. Probes ([results/v28_moe_specialization.json](results/v28_moe_specialization.json)) show spontaneous specialization without token-type supervision (e.g., `48.7%` closing brackets on Lens 0, `56.2%` newlines/indentation on Lens 3, `41.7%` LaTeX on Lens 1).
5. **HilbertDelta v29 — Orthogonal Corrective Delta (`OCD`, Verified & Active)** — [hilbert_delta/hilbert_ocd_scan.py](hilbert_delta/hilbert_ocd_scan.py) introduces a rank-1 orthogonal projection delta rule directly inside $m$-dimensional subgroups ($m \in \{2, 16, 64\}$) of the Slow half:
   - **Separated Address & Value:** Token-derived unit address $q_t = \text{normalize}(k_{\text{tok}} + \beta_k e_t)$ (so reassignments like *"Martin was the doctor"* $\to$ *"Megan became the doctor"* hit the same address) paired with a Fast-conditioned target $a_t = 3\tanh((a_{\text{tok}} + \langle v_0, \Psi_{\text{fast}}\rangle / \sqrt{m})/3)$.
   - **Innovation-Driven Orthogonal Write:** $\Psi'_{\text{slow}} = \Psi_{\text{slow}} + \eta_t (a_t - \langle q_t, \Psi_{\text{slow}}\rangle) q_t$, preserving all $m-1$ perpendicular directions to machine precision (`<1e-12` in FP64).
   - **Strictly Block Lower-Triangular Coupled Jacobian:** Fast uses Fast-only tile resonance, giving $\|J_{FS}\|_2 = 0.0$ and strictly contractive spectral radius $\rho(J_{\text{full}}) = 0.9939 < 1.0$ in pure OCD mode.
   - **Complex-Phase Conjugate Readout (`v29-B`):** Pairs adjacent coordinates $(2i, 2i+1)$ as 8,192 complex amplitudes for phase-conjugate retrieval $q^* \cdot \Psi$ at zero extra parameters or state bytes.

---

## Matched Controlled Benchmarks (`24.576M` Tokens, Exact `10.00 MB` 5-Domain Eval)

All runs below share identical token budget (`24.576M` tokens, seed `2026`), corpus order (Math, ArXiv, Code, Reasoning, English), tokenizer (`128K`), sequence length (`512`), and **`16,384`-float (`32 KiB BF16`) single-vector state** on a single RTX 5000 Ada Laptop GPU (`16 GB VRAM`). Raw JSONs are archived in [`results/`](results/).

| Model | Params | Speed | **10MB BPB ↓** | Rare `d1..16` ↑ | Rare `d16..64` ↑ | Rare `d64..256` ↑ | **MI `next512` ↑** | First-64 `.mind` Δ ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v23` Dense Relativistic | `192.64M` | `10.9k/s` | `1.43796` | `+3.883` | `+2.514` | `+0.971` | `62.24 bits` | `-0.225` |
| `v28-A` Dense Asymmetric | `188.42M` | `11.6k/s` | `1.43738` | `+3.916` | `+2.596` | `+0.996` | `64.03 bits` | `-0.229` |
| `v28-M2` Dense + 4 Query Lenses | `197.21M` | `11.3k/s` | **`1.43641`** | `+3.880` | `+2.567` | `+1.003` | `63.41 bits` | `-0.227` |
| `v28-M3` Dense + M2 + M1 MoE | `218.47M` | `11.0k/s` | `1.43791` | `+3.887` | `+2.617` | `+1.028` | **`67.51 bits`** | `-0.234` |
| `Iso120-8x` (`G16 O2`, `8L`) | `119.98M` | `10.5k/s` | `1.45291` | `+3.861` | `+2.487` | `+0.916` | `60.73 bits` | `-0.223` |
| `Iso120-8xC` (`G8 O1`, `8L`) | `119.98M` | `10.9k/s` | `1.45259` | `+3.868` | `+2.497` | `+0.923` | `60.71 bits` | `-0.223` |
| `Iso120-4x` (`G8 O2`, `8L`) | `119.91M` | `10.6k/s` | `1.44406` | `+3.907` | `+2.570` | `+0.964` | `62.39 bits` | `-0.226` |
| `Iso120-2x-Balanced` (`G2 O1`, `50/50`) | `120.07M` | `11.3k/s` | `1.43726` | `+3.995` | `+2.687` | `+1.053` | `65.10 bits` | `-0.232` |
| **`Iso120-2x-StrongQ` (`G2 O1`, `76/24`)** | **`120.07M`** | **`11.3k/s`** | **`1.43708`** | **`+4.052`** | **`+2.739`** | **`+1.078`** | **`65.43 bits`** | **`-0.237`** |

---

## Mechanistic & Interference Research

Direct causal interventions on trained checkpoints (zero weight updates):

- **[docs/hilbert_mechanisms.md](docs/hilbert_mechanisms.md)** — Division of labor between Slow and Fast halves (`0.3852` vs `0.0165 bpt` on prefix transplant), one-way `Fast → Slow` writing (`0.9550` vs `0.0074 bpt`), and distinct readout circuits for rare-word repetition (paired-coordinate product: `0.977 bpt`) vs matched bracket closure (learned query $\times$ state: `1.916 bpt`).
- **[docs/hilbert_interference.md](docs/hilbert_interference.md)** — Fixed-delay multi-assignment interference probes showing that much of apparent capacity loss under 6 competing role bindings is **midpoint shift / uncalibrated readout bias** rather than storage erasure (`+10.0 to +12.9 pp` recovery from zero-weight query calibration; `0.81` cosine alignment preserved inside the Slow half).
- **[docs/fibring_120m.md](docs/fibring_120m.md)** & **[docs/fibring_strides_speed.md](docs/fibring_strides_speed.md)** — Equal-budget sparse topology analysis, exhaustive prime-stride search (`47 → 127` achieving `16/16` coverage), and fast inverse-gather bridge kernels (`+13.2%` end-to-end throughput, `-1.01 GiB` VRAM).

![Multi-assignment interference and query calibration](docs/hilbert_interference.png)

---

## Quick Verification (Standalone, No Dataset Required)

All core mathematical properties, FibRing bijections/adjoints, MoE modules, coupled Jacobians, and (when CUDA + Triton are installed) fused Triton forward/backward gradients can be verified directly:

```bash
python tests/check_hilbert_v29_ocd.py
python tests/check_v29_directional_write.py
python tests/test_fibring.py
python tests/test_moe.py
```

---

## Scientific Scope & Active Roadmap

- **What is established:** A single `32 KiB` recurrent vector with zero attention, zero KV cache, and zero $d \times d$ matrix state achieves competitive 5-domain compression, strong long-distance rare-token recall, real stack-matched bracket sensitivity, and clean scaling under `2×` FibRing + `StrongQ` at `120M` parameters.
- **Current limitations:** Controlled R&D runs above are `24.576M`-token benchmarks on a single laptop GPU; zero-shot synthetic entity-role binding without dedicated binding supervision remains near chance, and selective reassignment under heavy distractor load is the primary target of `v29` (`OCD`).
- **Next milestones:**
  1. Complete `v29` GPU showdown (`OCD-16D`, `Pure OCD-16D`, `Complex Phase Readout`, `OCD-64D`) with repeated-fact, reassignment, and fixed-distance interference evaluations.
  2. Scale the verified `v28/v29` flagship (`16K`/`32K` state, `2×` FibRing + `StrongQ`) to multi-GPU `4×H200` training on large-scale corpora.

---

## Author & License

Created by **Wybren Kapenga**. Released under the [Apache 2.0 License](LICENSE).
