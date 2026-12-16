# HilbertDelta v23 intervention protocol

[Research note](hilbert_mechanisms.md) · [Probe](../scripts/probe_hilbert_mechanisms.py) · [Analysis](../scripts/analyze_hilbert_mechanisms.py) · [Figures](../scripts/plot_hilbert_mechanisms.py) · [Protocol checks](../tests/check_hilbert_mechanisms.py)

## Scope and design

This exploratory study freezes two checkpoints along one v23 pretraining trajectory. Both are 16,384-coordinate mirror-embedding models with a 2,048-dimensional concept embedding, 512-wide token processing, 768-wide readout, one token block, four read blocks, the 128K interface, cross binding and the relativistic scan. There is no Retina or multiresolution history. The eight-step training head is inactive in evaluation. Strict checkpoint loading succeeded. The early model is the 1,000-step checkpoint at 24,576,000 tokens. The later one continues it for 4,800 updates, reaching 142,540,800 total tokens. See the [earlier training and history report](hilbert_v27_multires_history.md). No binding-specific training, additional learned probe or checkpoint update was performed here.

The first question was whether the earlier synthetic fast/slow swap observation extends to real documents. The shift in loss under an exchange of the correct prefix for a different prefix is the central measurement. Prefix path interventions test how that predictive dependence is formed. Readout and extra write interventions were follow-ups. In particular the contrast between rare repeats and matched closers was selected after viewing results. The earlier checkpoint uses the same documents and shares a training lineage. This is a consistency check, not an independent replication.

## Data and alignment

1. Read the five-domain scientific 128K development corpus. Require at least 512 tokens in a document. Of 2,799 documents, 1,602 meet the length threshold. Randomly permute indices inside each domain with NumPy generator seed 28173. Pair adjacent indices without reuse. Drop the last index of each odd-sized stratum (one code and one reasoning document).
2. Use tokens 0–511 of each document, with zero-based indexing. Materialize the shifted embedding table once per batch. Encoder position 0 consumes BOS. Position 255 consumes token 254. At that cut the saved state has seen document tokens 0–254. Position 256 consumes the recipient's own token 255 and its mode and predicts target 256. The last prediction is target 511. All recipients get the correct local input at every continuation position.
3. Score the observed concept, leaf within its cluster, and applicable orthography using the repository's joint likelihood. Divide negative log likelihood by ln 2. Each target has unit weight. These are **bits per scored token**, not full-document bits per byte. We supply the real continuation on each step. No generated output feeds the next step.
4. Both documents in every pair serve as donor and recipient. For mask M and states A and B, use the donor coordinates on M and the recipient coordinates everywhere else. A fresh control starts the continuation at the learned bounded initial vector with the same local input. No intervention changes the target sequence or advances time.

The first suffix prediction always has one true input beyond the stored prefix. The reported horizon counts predictions from that cut. It does not report the distance to the most recent matching token. A fresh-state condition can also introduce a start-of-document mismatch. Swapped and partially patched states may be unusual for the receiving context.

## Event definitions

- A rare token has zero-based training-frequency rank ≥5,000, following the runner. We rank leaf IDs from the archived training counts. A rare prefix repeat has its **most recent** occurrence at 0–254. Occurrences at the bridge or earlier in the scored continuation exclude a target. A new rare token has no earlier occurrence anywhere in this window. Identity uses leaf ID, ignoring case mode. There are 5,439 rare prefix repeats and 22,471 new rare tokens.
- A matched closer is a standalone parenthesis, square bracket or brace closing token, optionally with one leading ASCII space. Scan a stack of openers, popping the most recent opener of the same kind even in a malformed sequence. Require its position to be 0–254. This yields 327 events in 213 document pairs across **all** domains. Quotes, comments and syntax are not parsed. These counts do not measure valid-code completion or prove that the model implements a stack.
- The horizon bins partition the 256 predictions. Token categories can overlap other categories. The write follow-up also excludes predictions 1–16 within repeats and closers. The remaining targets are at least 18 positions beyond their qualifying prefix event. These subsets have distinct distributions of token frequencies and contexts.

## Intervention definitions

Each scan tile has 128 entries. Positions 0–63 are called slow and 64–127 fast. The initialization code sets the update biases to uniform draws in [−5.5, −1.5] and [−1.5, 1.5], respectively, and the additive write biases to −2 and −4. We did not relabel coordinates using outcomes. See [model and readout](../igma/hilbert_delta_v16_128k.py), [scan and reference equations](../igma/hilbert_relativistic_scan.py), [shifted embeddings](../igma/hilbert_delta_v14_128k.py) and [loss calculation](../scripts/run_hilbert_delta_v14_128k.py).

| Stored key | Intervention |
|---|---|
| `own`, `donor`, `fresh` | Matched prefix, paired prefix, learned initial state |
| `slow`, `fast` | Exchange only the indicated 64 coordinates per tile |
| `random`, `other` | Uniform half in every tile and its complement, one fixed draw shared by all documents |
| `pairs`, `other_pairs` | Uniform 32 intact coordinate pairs per tile and the complementary pairs |
| `to_slow`, `to_fast`, `both` | Set the indicated **destination** additive gate bias to negative infinity. This zeros the partner write exactly. |
| `resonance` | Zero the fourth drive block, removing the tile response from the candidate while preserving the gate |
| `ema_slow`, `ema_fast` | Force the indicated candidate update rate to zero. The partner write remains active. |
| `delta` | Zero the explicit change-vector input to the read projection and the elementwise change skip. Previous and current state remain accessible. |
| `query` | Zero the read query projection output and its input-embedding coefficient, removing query × current state |
| `self` | Zero the learned coefficient on the current slow × fast product |
| `tie` | Zero both scalar weights on the direct transpose projections from the combined read signal into concept and leaf predictions |

For write interventions only the prefix is altered unless the name ends in `_continuous`, which also modifies the continuation. We compute the donor alternative using exactly the same intervention. Read interventions operate in the continuation alone. The code checks that the terminal state of the matched continuation is bitwise unchanged in every read condition, in every batch. It also checks that the original scores return after restoring the readout.

## Statistics and interpretation

The NPZ archives contain document IDs, domains, counts, summed bits by intervention and event, mean-state diagnostics and metadata. No document text or model weights are embedded. The JSON summary stores `[estimate, lower, upper]` in bits per target. The `own` row is absolute loss. Other single-condition rows subtract the matched unmodified loss. For a path P, define its loss of matching advantage by

$$
[L(\mathrm{donor})-L(\mathrm{own})]-[L(P,\mathrm{donor})-L(P,\mathrm{own})].
$$

This is stored as `P_lost_match`. An ablation can inflate both losses and still preserve their difference. The `direction` contrast subtracts the cost of blocking slow → fast from that of blocking fast → slow. For the readout interaction we compute the cost of removing the paired product minus the cost of removing the learned query, then subtract that difference for closers from the difference for rare repeats.

We resample the 800 document pairs with replacement within domain, preserving the original number of pairs per domain. For each of 4,000 draws (seed 128028) divide resampled sums by resampled target counts. Repeat all differences, including contrasts between checkpoints and target groups, within the same draw. Report percentile 2.5% and 97.5% limits. They quantify variability under resampling these pairs. They exclude training variation, alternative donor assignments, alternative random masks, model selection, comparison multiplicity and potential document-family dependence. The random-mask means average a mask and its complement. They are not averages over many mask seeds.

## Numerical checks

The main runs use BF16 autocast on the embedding and encoder, FP32 scan state and the runner's fast likelihood. On the first batch we replaced all input tokens and modes from position 255 onward with the corresponding donor entries and verified identical saved prefix states. The prefix also remained identical after restoring the write hooks. The uncut-versus-split late-checkpoint comparison on the first 16 documents gave a mean absolute difference of 0.01384 and maximum 0.16882 bits per target. The split and unsplit projections use different matrix shapes. The archived first_batch_split_max_state also compares a readout copy cast to the encoder dtype against the carried FP32 state, so it includes a rounding difference in BF16 runs. All reported intervention differences use the same split and batch shape within a run.

The three controls (own, donor and fresh) matched exactly in their per-document sums between each read or write follow-up and its checkpoint's primary run. The precision check repeats the first 16 pairs of each domain at the late checkpoint with autocast disabled in the embedding and encoder and batch size eight. The scoring helper still uses its usual BF16 autocast and BF16 leaf keys. On the first eight documents the mean absolute split discrepancy fell to 0.0000502 bits, maximum 0.05527. Comparing the same 160 documents across settings, the mean slow-half effect differed by 0.000011 bits per target, fast by 0.000030 and full by 0.000046. The reverse-write effect differed by 0.000212, which is material at its small scale. The check changes batch size as well as precision. It supports the large effects and limits interpretation of very small ones.

## Reproduction on Ubuntu

Run from the project root on a CUDA system with the project's KinToken utilities. The actual runs used the Ubuntu RTX 5000 Ada Generation Laptop GPU and PyTorch 2.8.0+cu126. The repository versions of the v14 embedding, v16 encoder, v23 scan and evaluation runner matched the Ubuntu copies by SHA-256 after newline normalization. Both checkpoints loaded with strict state-dictionary checks. The summary records the checkpoint and input-file digests. The main probe was extended with the readout and extra write flags over the course of the run. The older raw archives omit flags that had not yet been added. Flags omitted in those runs are off.

```bash
set -eu
export PYTHONPATH="$PWD/igma:$PWD/scripts:$HOME/tproxy/kintoken_v2"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
py=$HOME/tproxy-venv/bin/python
base=$HOME/tproxy/showdown/sci_v32_128k
runs=$HOME/tproxy/runs
early=$runs/v23_relativistic_mirror_auc8_25m/hilbert_delta_v16_128k_o1_s512_m16384_step1000.pt
late=$runs/v27/v23_16k_limit_143m/hilbert_delta_v16_128k_o1_s512_m16384_step4800.pt
"$py" tests/check_hilbert_mechanisms.py
probe_v23() {
    tag=$1
    ckpt=$2
    shift 2
    "$py" scripts/probe_hilbert_mechanisms.py --base "$base" --ckpt "$ckpt" \
        --out "results/mechanisms_$tag.npz" "$@"
}
probe_v23 late "$late" --batch 16 --bf16
probe_v23 early "$early" --batch 16 --bf16
probe_v23 precision "$late" --batch 8 --cap 16
probe_v23 read "$late" --batch 16 --bf16 --readout
probe_v23 writes "$late" --batch 16 --bf16 --write-check
probe_v23 read_early "$early" --batch 16 --bf16 --readout
python scripts/analyze_hilbert_mechanisms.py
python scripts/plot_hilbert_mechanisms.py
```

The last two commands can also be run alone on CPU using the committed arrays, NumPy and Matplotlib. The tests cover donor pairing, bridge exclusion, repeated tokens, matched closers, complement masks, gate directions, restoration and stratified bootstrap weights.

| Archive | Contents |
|---|---|
| [Early](../results/mechanisms_early.npz) · [Late](../results/mechanisms_late.npz) | Exchanges, fresh start and prefix write interventions |
| [Precision](../results/mechanisms_precision.npz) | 160-document numerical sensitivity check |
| [Read early](../results/mechanisms_read_early.npz) · [Read late](../results/mechanisms_read.npz) | Readout interventions with unchanged terminal state |
| [Writes](../results/mechanisms_writes.npz) | Candidate gate and continuous interventions, additional horizon subsets |
| [Summary](../results/mechanisms_summary.json) | Bootstrap intervals, checkpoint differences, control discrepancies, hashes and domain means |
