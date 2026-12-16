# FibRing v28 query coverage and bridge speed

## One proposed training change

Keep the 16,384-coordinate state and query output stride 47. For a new 8× training run change only the return stride from 239 to 127. Use 31 as a comparison if budget permits. Keep 239 as the default for old runs. The layer registers permutation buffers with `persistent=False`, so checkpoint reconstruction must recover the stride from the model configuration.

![One return group's source counts and physical block positions](fibring_strides.png)

### What the ring connects

Each column group of the query projection produces a set of 64-coordinate blocks. The query multiplies the state elementwise. The return projection reads a window in a different permutation of the same 256 blocks. For each return group we counted how many query groups supplied those blocks, using the layer's actual permutation buffers.

| Layout | Blocks read per group | Query groups reached with 239 | With 127 or 31 |
|---|---:|---:|---:|
| 4× G8 O2 | 64 | 8/8 | 8/8 |
| 8× G8 O1 | 32 | 4/8 | 8/8 |
| 8× G16 O2 | 32 | 8/16 | 16/16 |
| 16× G16 O1 | 16 | 4/16 | 16/16 |

On a ring of 256 blocks any odd stride is coprime to the ring size. The relative stride determines the interaction of two permutations. For return index j, its block came from query position `(j * return_stride * inverse_mod(47, 256)) mod 256`. The current pair gives a relative stride of 65. Since 65j = j + 64j, just four offsets repeat modulo 256. At G16 O1 each group gets four blocks each from four producers.

Of 128 odd return strides, eight give exactly one block per producer at G16 O1. We chose 127 by minimizing the sum of squared intersection counts across the four full-width drive projections (rates, values, keys and residual values), equally weighted at G16 O1. This is a geometric heuristic. At G16 O2, 127 reaches all 16 groups of each drive projection and gives each return group one fast and one slow block from each query group. Stride 31 has the same query coverage but reaches 16, 5, 14 and 16 drive groups respectively. The largest circular gap between sampled physical blocks is 99 with 127, 15 with 31 and 16 with 239. Thus 31 tests a more spatially distributed alternative.

These counts describe a single path. Other projections and dense layers also mix information. The coverage test gives no estimate of BPB. Compare matched data, seed, optimizer, implementation and budget with the original 8× run. Measure exact BPB, rare recall, bracket loss and wall time, then repeat promising differences across seeds. Keep the 120M comparison separate.

## GPU measurements

Windows RTX 5000 Ada Generation Laptop GPU, PyTorch 2.8.0+cu126. Each measurement covers one projection's forward and backward on 6,144 rows with BF16 input and upstream gradients and FP32 parameters. The original implementation uses the same layer instance as the variants. The benchmark uses CUDA events, ten rounds rotating method order and four passes per method per round. Times are medians. A temporary laptop power change was reported, so the table uses the repeat run. The two runs gave similar ratios. Power was not locked.

| Projection | Method | Original ms | Prototype ms | Speedup | Peak allocated MiB, original → prototype |
|---|---|---:|---:|---:|---:|
| 8× rates 512 → 16K | pack | 12.64 | 6.43 | 1.97× | 782 → 590 |
| 8× query 768 → 16K | pack | 11.30 | 5.11 | 2.21× | 597 → 597 |
| 8× return 16K → 768 | shift_small | 14.41 | 8.07 | 1.78× | 593 → 593 |
| 8× state 16K → 512 | shift_small | 13.99 | 7.84 | 1.78× | 589 → 589 |
| 4× query | pack | 11.73 | 5.58 | 2.10× | 600 → 600 |
| 4× return | shift_small | 14.65 | 8.33 | 1.76× | 600 → 600 |
| 16× query | stack_first | 8.11 | 4.73 | 1.71× | 587 → 587 |
| 16× return | stack_first | 8.00 | 4.64 | 1.72× | 396 → 397 |

Peak allocation is incremental above persistent tensors. Each listed prototype beat its original in all ten rounds of both runs. These are isolated projection timings at the **original** strides. They exclude the recurrent scan, tied transpose path, optimizer, data and evaluation. Full training throughput and convergence remain unmeasured.

### Implementation order

1. **Permutation backward.** For bijections gather by the inverse permutation in backward. This alone took the 8× query from 11.30 to 8.17 ms. Stack the FP32 sector matrices and cast once to reach 7.92 ms (`stack_first`). Keep separate 2D parameters for Muon.
2. **Down projection with overlap.** Rotate the second weight slices by +1 group and rotate their output by −1 group (`shift_small`). A 6,144 × 768 BF16 activation is 9 MiB. Rolling a full 6,144 × 16,384 activation moves 192 MiB. This change and the first step reproduced the BF16 outputs and gradients exactly on the tested inputs.
3. **Up projection with overlap.** Precompute the concatenated block indices of both narrow sectors. Gather once and use a single batched matrix multiply (`pack`). Duplicate indices require gradient accumulation, so keep ordinary gather backward here. The single product changes rounding relative to adding two BF16 partial results. The maximum relative L2 discrepancy across outputs, input gradients and individual parameter gradients was about 0.29% on the tested up projections. Validate this change separately in training.

The repeat run also checked outputs and all gradients against the original on four CPU FP64 rows at each actual layer shape with absolute and relative tolerances of 1e-10. The prototype operates on flattened inputs. Integration still requires restoring leading dimensions and testing the tied transpose path and whole model.

## Reproduction

Run from the mechanisms worktree. The source argument points at the separate v28 checkout containing `igma/hilbert_fibring.py`. The timing artifacts record its SHA-256. The first run predates the CPU FP64 checks.

```powershell
python scripts/analyze_fibring_strides.py --source C:/Code/Multi/igma --out results/fibring_strides.json
python scripts/plot_fibring_strides.py
python scripts/bench_fibring_layouts.py --source C:/Code/Multi/igma --out results/fibring_layouts_local.json
```

[Stride enumeration](../results/fibring_strides.json) · [First measurement](../results/fibring_layouts.json) · [Repeat measurement](../results/fibring_layouts_repeat.json) · [Prototype](../scripts/bench_fibring_layouts.py)
