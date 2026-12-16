# How competing assignments affect HilbertDelta

## Question

When a model loses accuracy with more people in a story, the target may be older, the set of possible answers larger, or unrelated writes may have changed what the model can retrieve. We held both delay and candidate set fixed. Our primary result concerns v23 after joint binding and language training. The two language-only checkpoints have a floor effect on this task.

![Accuracy and log odds by distractor load](hilbert_interference.png)

## Paired experiment

We drew 128 random orderings of the eight names and eight roles reserved in the original Oakhaven evaluation. The binding-specific training script excluded these names and occupations from its training lists. The language corpus may contain them, and these lists have appeared in previous evaluations. The templates are deliberately close to the binding training task.

Each story starts with two assignments such as “In town, Martin was the doctor. Elena was the baker.” The counterfactual version swaps only Martin and Elena. We ask both questions in both versions, each from an independent copy of the pre-question state. For instance, “Who was the doctor? It was”. Both the name frequency and the position of the correct answer are balanced within each set. This yields 512 decisions per delay and condition.

- The delay is exactly 64 or 256 tokens after the second sentence and before the question. The first role is five tokens older. Six five-token slots start the delay. We replace 0, 2, 4 or 6 neutral sentences with new, disjoint assignments at nested random positions. The remaining filler is identical across loads within each delay. Delays use different endings and repetitive filler, so interpret the within-delay comparisons first.
- The six-mention control replaces every added “was” with “saw”. We verified exactly six token changes. This retains the names, roles and lengths. It still introduces relations and changes the verb, so it only tests this particular wording contrast.
- For each question we score all eight single-token names with the model's concept, leaf and orthography probabilities. The **pair** score ranks only the two original names. The **eight** score ranks all eight names, including absent candidates when fewer people were introduced. Pair accuracy gives the model a shortlist it would not ordinarily have. Neither score measures unconstrained generation.
- Margin is the natural log probability of the correct name minus that of the other original name. Averaging over swaps and questions cancels common name preferences. A separate mention control presents only one of the original names and compares it with its absent alternative.
- We bootstrap 128 whole paired sets with replacement 5,000 times for percentile 95% intervals. They reflect prompt randomization within this small vocabulary and fixed models. They do not measure variation across training seeds.

## Binding-trained v23

| Tokens | Extra assignments | Pair accuracy | Eight accuracy | Correct vs swapped, nats |
|---:|---:|---:|---:|---:|
| 64 | 0 | 83.4% | 78.1% | 4.12 |
| 64 | 2 | 82.2% | 67.4% | 3.46 |
| 64 | 4 | 80.1% | 60.9% | 2.96 |
| 64 | 6 | 79.1% | 53.1% | 2.54 |
| 256 | 0 | 74.0% | 59.2% | 2.25 |
| 256 | 2 | 72.7% | 52.0% | 2.04 |
| 256 | 4 | 73.0% | 44.3% | 1.81 |
| 256 | 6 | 71.5% | 39.3% | 1.64 |

At 64 tokens, six assignments lowered eight-name accuracy by 25.0 percentage points (95% interval 20.5–29.3) and pair accuracy by 4.3 points (1.6–7.2). At 256 tokens the corresponding losses were 19.9 points (15.8–24.0) and 2.5 points (0.2–4.9). Pair margins fell by 1.57 and 0.61 nats respectively. Thus the original distinction weakens even when the answer set is restricted.

With six “saw” sentences, eight-name accuracy was 60.2% and 45.7%. Changing just the verbs to “was” cost 7.0 points (4.1–10.0) and 6.4 points (3.7–9.4). The pair accuracy contrasts for was minus saw were +0.4 and −0.2 points, both compatible with zero. At 64 tokens, the share of eight-name decisions won by either original name fell from 93.8% with neutral text to 65.6% with six assignments. Distractor names often outrank both original candidates.

## Inside the state

For each condition we measure the difference between the two states obtained by swapping only the initial names, immediately before the question. This is a causal effect of the swap on the state, including word order. It is not a count of bits or an isolated role representation.

| Delay | Mean difference norm, neutral → six | Mean cosine with neutral difference | Slow / fast difference norms with six |
|---|---:|---:|---:|
| 64 | 93.43 → 77.08 | 0.81 | 73.17 / 24.19 |
| 256 | 83.88 → 69.46 | 0.64 | 64.03 / 26.89 |

The swap leaves its larger imprint in the slow coordinates. Six assignments reduce the mean norm by about 17% at either delay and change its direction. Neither magnitude nor alignment by itself measures usefulness.

For an exploratory intervention we wrote each pair of states as a midpoint plus or minus half their difference. We exchanged these components between the loaded and neutral versions. Restoring the neutral difference at the loaded midpoint raises eight-name accuracy from 53.1% to 61.5% at 64 tokens and changes 39.3% to 38.7% at 256 tokens. Restoring the neutral midpoint while retaining the loaded difference gives 71.5% and 52.3%. These artificial hybrids can leave the training distribution. Up to 1.41% of coordinates on average in a binding condition exceeded ±3. No clipping was applied. This test cannot uniquely separate damage during storage from interference during readout.

## Can another read recover useful information?

In a second experiment we used all eight assignments, asked about **every** role from copies of the same pre-question state, and retained every candidate log probability. That gives 2,048 decisions per delay on 128 paired sets. The first experiment scores only the two oldest roles, so the two experiments have different denominators. In the first two roles the ordinary scores differed by less than 0.6 percentage points between runs with different batch shapes.

Let L(r,n) be the log probability of name n when asked about role r. We ranked names three ways.

1. **Ordinary** uses L(r,n).
2. **Fixed correction** subtracts each name's mean log probability over all roles and stories from a separate set at the same delay. We fit eight constants without labels on the alternate set and tested on the original set, then reversed the procedure.
3. **Story correction** subtracts each name's mean log probability over all eight role questions in the current story. This gives the same ranking as subtracting the mean over the seven other questions. No matching constraint is enforced. Each question can independently pick any name.

| Test set | Delay | Ordinary | Fixed correction | Story correction | Story gain over fixed, points (95% interval) |
|---|---:|---:|---:|---:|---:|
| Original | 64 | 52.2% | 59.0% | 62.2% | +3.2 (1.5 to 4.6) |
| Original | 256 | 38.4% | 48.3% | 51.3% | +3.0 (1.5 to 4.5) |
| Alternate | 64 | 51.1% | 57.8% | 61.8% | +4.0 (2.7 to 5.4) |
| Alternate | 256 | 39.6% | 45.6% | 50.9% | +5.3 (3.5 to 6.7) |

The alternate panel uses new random draws from the same words, “At the meeting”, “worked as the” for the two original assignments, and “They identified the [job] as” for all questions. The two sets share the six extra assignment templates and vocabulary. The bootstrap refits offsets after resampling calibration and test panels independently. Results in the two directions are related.

Most of the gain is reproducible with a fixed preference correction learned on different stories. A further 3–5 points depend on story-specific scores in this test. Subtracting a single generic “person” question was less consistent. These are exploratory closed-set diagnostics with a known vocabulary and, for the story correction, extra queries. There was no parameter update. They do not measure free generation, BPB or an intrinsic memory limit.

## Language-only controls and implications

Plain pretrained v23 and v28 Iso120-4× G8 O2 both scored 12.5% among eight even on neutral stories, with approximately 50% pair accuracy. With six assignments the story correction produced 13.1% / 12.1% on v23 and 13.5% / 13.0% on v28 at 64 / 256 tokens. The swap changed the actual state in both models. It did not yield reliable role retrieval. Small state distances and chance scores do not establish that the answer is absent from the vector.

The most direct next test is to give v28 the same binding training as v23 and rerun before comparing architecture variants. To test a single-query improvement, use centered multi-question scores as a training target on separate training words, keep ordinary LM replay and test on new names, jobs and prose with no test-time offsets. Include a plain binding-loss control at equal training cost. To investigate a capacity law, vary state width, number of bindings, and their similarity independently at matched delays and training budgets. This pilot does not establish a scaling law.

## Reproduction and artifacts

We used the Windows RTX 5000 Ada, PyTorch 2.8.0+cu126, triton-windows 3.4.0.post21, BF16 autocast with FP32 state, and strict checkpoint loading. The prefix consumes the initial BOS and all context tokens. Each branch then consumes the question without another BOS. A full-prompt check on the first batch of each task/delay compared one world and question per set against the split calculation. The largest observed candidate discrepancy was 0.074 nats. Small BF16 effects warrant caution at near-zero margins.

The source is the separate v28 checkout with the KinToken repo alongside it. Checkpoint hashes and model construction arguments are in the JSON files. The following paths refer to copies on this laptop. The `joint.pt`, `base.pt` and `iso4.pt` files came respectively from Ubuntu runs `v23_rel_joint_polish_1200` step 1200, `v23_relativistic_mirror_auc8_25m` step 1000 and `v28/iso120_4x_g8o2` step 1000.

```powershell
$cache = "D:/tproxy/bench_tmp/hd_interference"
$source = "C:/Code/Multi/igma"
$env:PYTHONPATH = "$cache/deps;$source/scripts;$source/igma;C:/Code/Multi/kintoken/model"
$probe = "scripts/probe_hilbert_interference.py"
$common = @("--source", $source, "--data", "D:/tproxy/showdown/sci_v32_128k")
foreach ($model in @("joint","base","iso4")) {
    $spec = @("--ckpt", "$cache/$model.pt")
    if ($model -eq "iso4") { $spec += @("--config","$source/results/iso120_4x_g8o2_summary.json") }
    python $probe @common @spec --out "results/interference_$model.json"
    python $probe @common @spec --contrast --batch 6 --out "results/interference_contrast_$model.json"
}
python $probe @common --ckpt "$cache/joint.pt" --contrast --batch 6 --alternate --seed 92026 --out results/interference_contrast_alternate.json
python scripts/analyze_hilbert_interference.py
python scripts/plot_hilbert_interference.py
```

[Main results](../results/interference_joint.json) · [v23 control](../results/interference_base.json) · [v28 control](../results/interference_iso4.json) · [All roles](../results/interference_contrast_joint.json) · [Alternate text](../results/interference_contrast_alternate.json) · [Calibration](../results/interference_calibration.json)

Each probe JSON has a matching NPZ. The main arrays use panel × condition × metric in the order specified by the JSON. Contrast arrays contain log probabilities ordered by panel × world × question × candidate. The ninth question is the generic control. Names and roles are in panel order, with the first two names exchanged in the second world. The primary panel seed was 20261217 and batches contained two panels. Contrast batches contained six panels.
