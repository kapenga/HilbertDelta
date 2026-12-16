# Which FibRing cut should get the readout budget?

I favor 4× for the lowest bits per byte at 24.576M training tokens, with 8× the closest challenger. This is a forecast. The CPU check constructs the four proposed networks, counts trainable tensors and exercises causality, document resets, auxiliary targets and probability normalization. The 120M layouts still need training.

![Allocation of parameters between bridge matrices, read blocks and common model weights](fibring_120m.png)

[Vector figure](fibring_120m.pdf) · [Exact counts and checks](../results/fibring_120m.json) · [Construction code](../scripts/plan_fibring_120m.py)

## Keep the query at the same depth

In the v28 runner the read query executes before block index `n_read_blocks // 2`. Increasing depth pays for extra transformations both before and after the query. At six, eight and ten blocks the query sees three, four and five preceding blocks. The corresponding models have 120,501,698, 116,833,730 and 121,292,226 parameters. A ninth block on 8× puts it at 123,126,210.

Use eight read blocks, a 1,024-wide readout, two 512-wide tick blocks and a single 16,384-coordinate state throughout. Keep the 2,048-wide concept embedding, mirror embedding, asymmetric partner write, sparse concept projection, disabled explicit delta read, and eight-step auxiliary loss from the FibRing runs. Each saved ring-matrix parameter goes into the hidden dimensions of the eight readout SwiGLU blocks, rounded to multiples of 64. One additional hidden feature costs 3 × 1,024 weights across the two input projections and output projection.

| Cut | Groups | Sectors per window | Readout hidden widths, in order | Total |
|---|---:|---:|---|---:|
| 4× | 8 | 2 | 1536, 1472, 1536, 1472, 1536, 1536, 1472, 1536 | 119,913,922 |
| 8× | 16 | 2 | 2176 in every block | 119,979,458 |
| 16× | 16 | 1 | 2496 in every block except 2560 in block 5 | 119,913,922 |
| 8× control | 8 | 1 | 2176 in every block | 119,979,458 |

**Why 4× could win.** In each drive projection a coordinate can draw from 128 tick features at 4×, 64 at 8× and 32 at 16×. A row of the projection reading the state sees 4,096, 2,048 or 1,024 coordinates, respectively. The dense processing around these bridges mixes features globally. The readout can improve a prediction, but its output has no direct route back into the recurrent write on that step. The 8× bet is that the extra 16.32M read-block parameters compensate for lower connectivity across these operations. The 16× bet gains a further 8.06M while halving connectivity again.

**Why run the fourth layout.** At equal density the 8× control uses eight groups and one sector each. Both 8× models have the same fan-in, total parameters and hidden widths. They differ in overlap, group count, sector-matrix shape and data movement. The result tests the trade between those layouts. Overlap alone would need a further control. The original 4× versus 16× sweep changed density and overlap simultaneously. The dense v28-A comparison also changes the explicit delta read.

## Reproduce the map

The measurements used the Ubuntu v28 FibRing checkout during the 8× run, with its matching KinToken utilities. Point `--source` to the project containing `igma/hilbert_fibring.py` and the FibRing-enabled runner. On this machine the runner also imports earlier utilities from the v27 script directory.

```bash
export PYTHONPATH="$HOME/tproxy/runs/v27/src/scripts:$HOME/tproxy/kintoken_v2"
"$HOME/tproxy-venv/bin/python" scripts/plan_fibring_120m.py \
    --source "$HOME/tproxy/runs/v28/src" \
    --base "$HOME/tproxy/showdown/sci_v32_128k" \
    --out results/fibring_120m.json
python scripts/plot_fibring_120m.py
```

For training, apply `resize_readout(model, widths)` from the construction code immediately after model creation, before loading a checkpoint or creating the optimizer. Save the widths alongside each checkpoint and reuse them before loading in evaluation and capacity scripts. The default v28 builder uses twice the read width in every block. The map uses the original initialization convention for the replaced matrices. The GPU training kernel, memory demand, throughput and model quality still require measurement.

Use full 10 MB dev BPB as the primary endpoint at 24.576M targets. Keep the stream, hyperparameters and auxiliary loss fixed. Report wall time, token throughput, peak memory, long bracket loss and rare recall alongside the result. If the two best BPBs are close, repeat them on matched fresh seeds before selecting a default.
