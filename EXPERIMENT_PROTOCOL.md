# Experiment Protocol

Version 0.1, 2026-12-26. Status: DRAFT, no experiment has been run.
Freeze this file before opening any test split. Record later changes in the amendment table, with a reason.

## 1. Question

A decision model returns a probability for every possible outcome, and does so fast
([reference post](https://deepschool.ai/blog/2026-12-24-jev.html)). The options may differ on every input.

The post reads option-letter logits, then averages over K rotations of the options to reduce letter bias.
It reports about 50 ms without debiasing and 100 ms with it (Qwen3.5-2B, L40S). It reports no accuracy
or calibration, and it calls its view that debiasing is unnecessary in larger models untested.

**Primary question:** for a 350M model, can a one-pass correction replace K-pass rotation without losing accuracy?

### Novelty status

- Label-logit softmax, rotation averaging and constrained decoding: known. Reproducing them is engineering.
- Estimating and removing a label prior: known (contextual calibration, Zhao et al. 2021; PriDe, Zheng et al. 2023).
- Possible contribution: the accuracy, calibration and latency trade-off for a very small hybrid
  convolution/attention model on a laptop. A literature check is required before claiming any novelty.

## 2. Fixed setup

| Item | Value |
| --- | --- |
| Model | `LiquidAI/LFM2.5-350M`, revision `9921cd4d82c0e3986887aa4b376f9446729ef8a3` |
| Architecture | 16 layers: 10 convolution, 6 attention; hidden size 1024; bf16 weights run as float32 |
| Hardware | Apple M5, 16 GB |
| Runtime | Python 3.12, mlx 0.33.0, mlx-lm 0.32.2 (includes `lfm2`), transformers 5.27.1 |
| Seeds | 0 for data; 0, 1, 2 for calibration-set sampling |

LLM weights stay frozen. Learned components on top of frozen features are allowed, but are reported in a
separate supervised track (section 8).

Verified on 2026-12-26: after the chat template and the prefix `{"move":"`, each letter `a` to `j` is one token
and the prefix tokens do not change. The same holds for `true` and `false` after `{"jump":`.

## 3. Methods

Let `z_i` be the logit of letter `i` at the answer position, for K options.

| ID | Method | Passes | Extra data |
| --- | --- | --- | --- |
| M1 | Softmax over `z` | 1 | none |
| M2 | Prior-corrected: softmax over `z_i - b_i` | 1 | N unlabeled prompts |
| M3 | Average of 2 rotations (offsets 0 and K/2) | 2 | none |
| M4 | Average of all K cyclic rotations (the post's method) | K | none |

For M2, `b_i` is the mean over calibration prompts of the centred logit of letter `i`, with option order
randomised so that content is independent of the letter. Primary N = 256. Ablation: N in {16, 64, 256}.
Estimate `b` separately for each K and prompt format.

M4 cancels an additive letter bias. It does not cancel interactions between adjacent options, because cyclic
rotation keeps neighbours together. Treat it as a strong reference, not as ground truth.

### Baselines

- Uniform chance and most frequent letter.
- Option-text likelihood, both summed and length-normalised.
- Small sentence encoder (`all-MiniLM-L6-v2`): cosine similarity between question and option.
- Free generation with parsing, to show the cost of not constraining output. Parse failures count as errors.

Constrained greedy decoding of one letter gives the same argmax as M1 by construction. It is a correctness test
for the code, not a baseline. Speculative decoding is out of scope for single decisions for the same reason:
the prefix is known, so one forward pass already gives the full distribution.

## 4. Data

| Dataset | Role | K |
| --- | --- | --- |
| ARC-Easy + ARC-Challenge, 4-option items | primary, pooled | 4 |
| CommonsenseQA validation | secondary, tests transfer to another K | 5 |
| BoolQ validation | secondary, binary `true` / `false` | 2 |

- Use ARC train and validation splits for prompt choice and for estimating `b`. Use the ARC test split once.
- CommonsenseQA and BoolQ: use train for development and validation as the held-out set.
- Pin dataset revisions. Remove exact duplicate questions across development and held-out data.
- Shuffle option order once per item with seed 0, so gold-letter imbalance cannot help a biased model.
- These benchmarks are public and may be in the pretraining data. Compare methods on the same model;
  do not present absolute accuracy as evidence of generalisation.

## 5. Hypotheses

Thresholds are judgement calls fixed in advance, not values taken from prior results.

| ID | Prediction | Rejected if |
| --- | --- | --- |
| H1 | Letter bias is large: on at least 20% of primary items, M1's chosen option changes under some rotation | flip rate is below 20% |
| H2 | M4 is at least 2 points more accurate than M1 on the primary set | the 95% CI for M4 - M1 lies below 2 points |
| H3 (primary) | M2 is non-inferior to M4 in accuracy, margin 2 points | not supported unless the lower one-sided 95% bound of M2 - M4 is above -2 points |
| H4 | M4 has at least 1.5x the median latency of M1, with rotations batched | ratio is below 1.5 |

If a CI spans the threshold, report the result as inconclusive. H3 matters only if H2 holds: if rotation does not
help, M2 matching it says nothing. In that case compare both with M1 and report that debiasing was not useful.

**Power, H3.** Assume 20% of items are discordant between M2 and M4. The standard error is about
`sqrt(0.20 / n)`: 0.76 points at n of about 3,500, which gives roughly 84% power at a true difference of zero.
A 1-point margin would be underpowered. Recompute with the discordance measured on development data before freezing.

## 6. Metrics

- Accuracy. Paired bootstrap over items, 10,000 resamples.
- NLL and Brier score (primary probability metrics). ECE with 15 equal-mass bins (descriptive only).
- Flip rate across rotations, and total variation between the mean letter distribution and uniform.
- Latency per decision: median and p95, tokenisation included, model load excluded.

Averaging probabilities (M4) tends to soften them, so it can improve NLL without better ranking. Report NLL both raw
and after fitting one temperature per method on development labels. Mark the second as label-using.

### Latency procedure

20 warm-up calls, then 200 decisions from a fixed prompt set, 3 repeats, method order randomised. Force evaluation
with `mx.eval` before stopping the timer. Run on mains power with other heavy applications closed. Report prompt
length. For M4, report batched and sequential rotations.

## 7. Stages and stopping rules

1. **Correctness.** Compare MLX and Transformers letter logits on 50 prompts. Check that batched and unbatched
   results agree, since left padding can corrupt convolution state. Check that constrained greedy matches M1.
   Do not continue until all pass.
2. **Development pilot.** 300 ARC development items, M1 and M4, three prompt formats. Choose one format by M4 NLL and
   report all three. Stop and reconsider the task if M4 accuracy is not clearly above 25%.
3. **Freeze** this protocol: prompt, N, sample size and thresholds.
4. **Held-out run**, once, all methods and baselines. Save per-item logits so later analysis needs no new inference.
5. **Report** all hypotheses, including failures, in `EXPERIMENT_LOG.md`.

## 8. Deferred

- Supervised track: linear probe on frozen hidden states against logistic regression on encoder embeddings, on a
  fixed-label task. Both get the same labels.
- Several decisions in one response: joint JSON against independent passes. Later answers in a joint response can
  depend on earlier ones, so accuracy must be measured as well as speed.
- Quantisation (8-bit, 4-bit) and its effect on letter bias.

## 9. Threats to validity

- One model and one hardware target: no claims about model size or other architectures.
- Letter bias may depend on the prompt format, so the pilot reports all three formats.
- `b` estimated on ARC may not transfer. Test ARC-estimated `b` on other 4-option data before claiming generality.
- Option probabilities are model preferences, not outcome probabilities, unless calibration shows otherwise.

## Amendments

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-26 | Run the model in float32 instead of bf16 | bf16 on the GPU shifted letter probabilities by up to 0.08 against the reference; found in stage 1, before any benchmark data |
