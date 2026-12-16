# Where HilbertDelta v23 carries a document prefix

**Research note · 16 December 2026 · model source ead8166**

In a frozen 142.54M-token HilbertDelta v23, exchanging the slower 8,192 coordinates between same-domain documents increased loss by **0.385 bits per target**. Exchanging the faster 8,192 cost **0.016**. Over predictions 129–256 after the exchange, the costs were 0.0970 and 0.00023. A matched random half cost 0.0328 in that interval. The fast half mattered most near the boundary. It also supplied an input to a write into the slow half while the prefix was being encoded.

These are effects of interventions on the model's predictions. They quantify dependence on the correct prefix. They do not measure storage capacity, prove symbolic variable binding, or establish that a component can be removed during training.

![Cost of exchanging equal-sized coordinate sets over five forecast intervals and of exchanging an entire state on three kinds of targets](hilbert_mechanisms.png)

**Figure 1.** Each recipient reads its own continuation. Panel A uses the late checkpoint and a logarithmic vertical scale. Random averages two complementary half masks. Panel B exchanges the entire vector. Numbers below the labels count target tokens. The closer sample includes three bracket types across all domains. Error bars are pointwise 95% bootstrap intervals over document pairs, stratified by domain. [Vector figure](hilbert_mechanisms.pdf) · [Methods and reproducibility](hilbert_mechanisms_methods.md) · [Estimates and intervals](../results/mechanisms_summary.json)

The clearest task difference appeared in the readout. **Rare repeats were more sensitive to removing a product of paired state coordinates. Closing brackets were more sensitive to removing a learned query.** The pattern was present at both checkpoints. [Section 4](#4-two-kinds-of-information-use-different-paths) gives the interventions and uncertainty.

## 1. What the model computes

The recurrent quantity is one 16,384-coordinate vector. In the evaluated implementation its carried tensor is FP32, or 64 KiB per sequence. A BF16 serialization would take 32 KiB. No attention cache or v27 history is present. The next update also receives the current input symbol and its mode. In chunked scoring the caller supplies the boundary token needed by the previous-token embedding convention.

Within the recurrent scan, each of 128 tiles contains 64 coordinate pairs. In a pair one member starts with a slower update rate and the other with a faster one. These labels describe **initialization**. Both rates remain learned and input-dependent. In particular, the assignment of the first and second halves and the asymmetric gate biases were designed into the model. The observed specialization is not evidence that an unbiased vector spontaneously divided itself.

For coordinate $i$ and its partner $j$, let $p$ be the incoming state, $s$ the shared tile response, $K_k$ the input-dependent key, $g_i$ the update gate and $w_i$ the learned feedback coefficient. Token-conditioned drives are abbreviated below. The implemented recurrence, omitting finite-precision details, is

$$
s=\frac{1}{\sqrt{128}}\sum_{k\in\mathrm{tile}} K_k p_k,\qquad
e_i=(1-g_i)p_i+g_i\,3\tanh\!\left(\frac{x_i+w_i p_i+v_i s}{3}\right),
$$

$$
d_i=3\tanh\!\left(\frac{a_i b_i p_j}{3}\right),\qquad
p'_i=\frac{e_i+d_i}{1+e_i d_i/9}.
$$

The first path blends a candidate with the old coordinate. The candidate can use the tile response. The second path multiplies the old partner by a token-dependent coefficient. Both use the old state simultaneously. The partner contribution is outside the first update gate, so a coordinate can keep most of its prior value while accepting a new contribution. The recurrent scan has no direct state mixing across tiles. Dense projections in the readout combine signals from across the vector. The resulting prediction does not feed back as another recurrent vector.

### A useful constraint for future stabilization work

The partner update is additive in the transformed coordinate $u(p)=\operatorname{atanh}(p/3)$,

$$
u(p'_i)=u(e_i)+a_i b_i p_j/3.
$$

This identity applies only to the final combination. The first path can still erase information, and $p_j$ changes at every step. The kernel sets $a_i=0.5\,\sigma(\cdot)$ and $b_i=1.5\tanh(\cdot)$. With $|p_j|\le3$,

$$
|d_i|\le3\tanh(0.75)\approx1.90545,\qquad
1+e_i d_i/9\ge1-\tanh(0.75)\approx0.36485.
$$

A proposed cap of 2.4 on **this post-tanh partner term** would therefore never engage for in-bound finite states. The kernel already clips the candidate's internal exponential argument. There is no separate final clamp on the state here. Bounded states do not guarantee bounded backpropagation. Even holding $d_i$ fixed,

$$
\frac{\partial p'_i}{\partial e_i}
=\frac{1-d_i^2/9}{(1+e_i d_i/9)^2}
$$

can approach $\exp(1.5)\approx4.48$ for opposite signs. The full Jacobian also contains feedback, partner and tile terms. This bound identifies a possible source of amplification. It does not diagnose the earlier training failure.

## 2. Where the useful prefix survives

Every number below is **additional bits per target** relative to the recipient's own unmodified state. A larger positive number means that intervention harmed prediction more. We compared the first 512 tokens in each of 1,600 development documents using 800 disjoint same-domain pairs. The model consumed BOS and 255 document tokens before the swap. Each recipient retained its own next input token and mode. We scored the subsequent 256 predictions under teacher forcing.

| Exchange or reset | All targets | 1–4 | 5–16 | 17–64 | 65–128 | 129–256 |
|---|---:|---:|---:|---:|---:|---:|
| Entire state | 0.4265 | 4.108 | 1.995 | 0.7903 | 0.2849 | 0.0987 |
| Fresh initial state | 0.3311 | 3.792 | 1.719 | 0.5738 | 0.1953 | 0.0697 |
| Slow half | 0.3852 | 2.665 | 1.788 | 0.7553 | 0.2787 | 0.0970 |
| Fast half | 0.0165 | 0.858 | 0.044 | 0.0037 | 0.0008 | 0.00023 |
| Random half | 0.1137 | 1.019 | 0.476 | 0.2038 | 0.0831 | 0.0328 |
| Random half, pairs kept together | 0.1142 | 1.021 | 0.478 | 0.2051 | 0.0835 | 0.0330 |

The slow-minus-random difference was **0.272** [0.265, 0.278] bits per target. The two random controls gave similar means even though only one kept partners together. The slower coordinates had lower mean document RMS at the cut (0.905 versus 1.222). Magnitude alone would have ranked the halves in the wrong order. The full swap hurt more than a fresh start. An incompatible prefix can interfere with prediction in addition to depriving the model of useful context. The costs of swapping the two halves separately need not sum to the full-swap cost.

The effect held across the five corpus domains.

| Domain | Documents | Full | Slow | Fast | Block fast → slow write in prefix |
|---|---:|---:|---:|---:|---:|
| Math | 408 | 0.4242 | 0.3807 | 0.0165 | 0.1542 |
| arXiv | 256 | 0.4741 | 0.4207 | 0.0184 | 0.1404 |
| Code | 316 | 0.3900 | 0.3528 | 0.0169 | 0.1443 |
| Reasoning | 294 | 0.4866 | 0.4436 | 0.0173 | 0.1394 |
| English | 326 | 0.3730 | 0.3420 | 0.0138 | 0.1499 |

## 3. How information gets there

Blocking only the **fast → slow** multiplicative term during prefix processing cost 0.1465 bits per target on the correct document. Blocking the reverse direction cost 0.0003. The paired difference was 0.1461 [0.1416, 0.1508]. Both paths were back on for every scored target. The distinction between a late state swap and an earlier write intervention matters. A short-lived signal can be important for forming a lasting state even if replacing it at the boundary has little effect several steps later.

| Prefix intervention | All | Rare repeat | New rare token | Matched closer |
|---|---:|---:|---:|---:|
| Full donor state at boundary | 0.4265 | 2.8785 | 0.4622 | 6.0990 |
| Block fast → slow | 0.1465 | 1.6564 | 0.0799 | 0.3187 |
| Block slow → fast | 0.0003 | 0.0051 | −0.0006 | 0.0041 |
| Block both partner directions | 0.1465 | 1.6571 | 0.0800 | 0.3206 |
| Remove tile response from candidate | 0.0124 | 0.0718 | 0.0082 | −0.0062 |

A second control tests whether removing a path merely makes all states less usable. Compare **wrong prefix loss minus right prefix loss**, using the same intervention on both. With fast → slow blocked, the full swap penalty fell from 0.4265 to 0.1601 bits per target, a reduction of 0.2664 [0.2595, 0.2731]. On rare repeats it fell by 2.045 [1.953, 2.133] bits. A less informative donor can also be less disruptive. The reduction reflects both effects and cannot be interpreted as a literal fraction of memory stored.

## 4. Two kinds of information use different paths

![Effect of removing individual write or read paths on rare repeats and matched closing tokens](hilbert_pathways.png)

**Figure 2.** Changes in correct-prefix loss on two target groups, with 95% intervals. Panel A removes a path during prefix formation and restores it before scoring. Panel B removes a path from the prediction computation during the continuation. Its terminal state must remain bitwise identical to the control. Negative costs indicate an improvement on that subset. [Vector figure](hilbert_pathways.pdf)

For a **rare repeat**, the last occurrence of the same low-frequency leaf ID must be in the saved prefix. For a **matched closer**, an opener of the same bracket kind must be in the prefix. This is a token-based stack heuristic on all five domains. The 327 closers are not a code-only benchmark.

### Forming the state

Blocking the fast candidate update while reading the prefix cost 1.983 bits per rare repeat. Blocking the slow candidate update cost only 0.153. On closers the slow candidate cost 2.941 [2.506, 3.403], while the fast one cost 0.695. The fast candidate appears important for bringing in content even though the fast state itself has a short-lived effect once the prefix has ended.

| Targets after excluding the first 16 predictions | Count | Full state swap | Block slow candidate | Block fast → slow |
|---|---:|---:|---:|---:|
| Rare repeats | 4,546 | 2.084 | −0.051 | 1.334 |
| Matched closers | 127 | 2.160 | 1.282 | 0.143 |

In this later subset the full swap penalties are similar, yet the intervention pattern persists. Among the 127 closers the difference between blocking the slow candidate and blocking fast → slow was 1.139 [0.649, 1.769] bits. This is an exploratory follow-up. The two sets of targets differ in frequency and predictability. Removing a gate also changes later partner inputs, so these results cannot by themselves identify a dedicated circuit for syntax.

### Using the state

The readout has access to the prior vector, the updated vector $z$, its change, and the token embedding. One of its learned transformations forms a query $q$ and a combined signal

$$
u_i=q_i z_i + c_i z_i z_j.
$$

Here $j$ denotes the coordinate paired with $i$ and $c_i$ is learned. This signal enters the read network, a skip connection and tied projections back to the concept and leaf spaces. The predicted direction is normalized after these contributions are combined. The model also predicts a radius. The explicit state difference is one of several inputs to the prediction. It is not itself the predicted token direction.

| Remove during prediction | All | Rare repeat | New rare token | Matched closer |
|---|---:|---:|---:|---:|
| Explicit state change inputs | 0.0708 | 0.0470 | 0.0791 | 0.0127 |
| Paired product | 0.3521 | 0.9770 | 0.1084 | 0.0335 |
| Learned query term | 0.9562 | 0.5479 | 0.5624 | 1.9157 |
| Both tied projections | 0.0622 | 0.1542 | −0.0635 | −0.2435 |

The relative cost of removing the paired product instead of the query was **+0.429** [0.334, 0.523] bits for rare repeats and **−1.882** [−2.144, −1.614] for matched closers. The difference between these contrasts was **2.311** [2.034, 2.594] bits. At the earlier checkpoint the same interaction was 1.934 [1.706, 2.171] bits. The two readout paths already showed the same ordering on these documents at 24.58M training tokens.

Two qualifications matter. First, removing explicit change inputs leaves current and previous state available, so the model can still use their difference indirectly. Second, the learned query helps prediction generally. Removing it raises the cost of new rare tokens too. The paired product shows a more selective penalty for rare repeats. Its removal reduced the correct-versus-wrong prefix advantage by 0.863 [0.801, 0.927] bits on rare repeats, versus 0.010 [0.001, 0.019] on new rare tokens.

## 5. What changed with training?

| Same examples and masks | 24.58M tokens | 142.54M tokens | Change |
|---|---:|---:|---:|
| Unmodified loss | 5.562 | 4.893 | −0.669 |
| Full swap penalty | 0.320 | 0.426 | +0.106 |
| Full swap penalty on rare repeats | 1.934 | 2.878 | +0.945 |
| Full swap penalty at predictions 129–256 | 0.0568 | 0.0987 | +0.0419 |
| Slow half swap penalty | 0.292 | 0.385 | +0.093 |
| Fast half swap penalty | 0.011 | 0.016 | +0.006 |

Changes use unrounded values. The early checkpoint already depended strongly on the slow half. With more training, its successor used the correct prefix more effectively on these examples. For rare repeats the full-swap penalty grew by 0.945 [0.883, 1.006] bits. The fresh-state penalty also grew, from 1.625 to 2.441. Both models belong to the same training trajectory. This comparison does not isolate additional training tokens from the learning-rate schedule or other continuation choices.

## 6. Consequences for development

1. **Keep the fast state in the next baseline.** It is useful for constructing the slower trace. Weak effects from swapping it late do not justify cutting its width. Test a narrower fast half only against an equal-parameter control with the same prefix-formation measurements.
2. **Test a one-way partner write first if simplifying the scan.** Continuously disabling slow → fast cost 0.00735 [0.00624, 0.00854] bits per target. Disabling fast → slow cost 0.955 [0.931, 0.980]. Disabling the tile response continuously cost 0.196 [0.192, 0.201]. A newly trained one-way variant might recover some of its loss or sacrifice other capabilities. These interventions kept the dense projections and kernels intact, so they give no speed estimate.
3. **For selective revision, measure the old and new associations separately.** In paired edit stories, block the fast → slow write only at the new occupation, then separately remove the paired product only at the query. Test whether the new name loses its advantage and whether the stale name remains represented. Include an unchanged job and an unrelated second edit. This follows the observed sensitivity to lexical repeats without assuming entity-role reassignment works the same way.
4. **Before making a general claim**, repeat the readout contrast on new documents and independently trained seeds. Match closure and lexical events on distance and baseline loss, and separate code from mathematical notation. A held-out intervention test would distinguish the present exploratory finding from a transferable mechanism.
