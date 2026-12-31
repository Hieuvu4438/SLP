---
status: abandoned   # exploring | promising | final | abandoned
created: 2026-12-29
---

# accord_flow

Closed as an idea (30/12/2026): inside one network the two readings err alike, and agreeing adds 0.016 to the body and nothing to the hands. What stays is that the reading `plan` gets better by learning next to `words` on CSL-Daily (-0.089 / -0.102 at equal length, half of it from the doubled compute). On PHOENIX the same training is worse by 0.200 / 0.339 with the training error well below that of the reported method (`docs/slp_research/lab/obey/claude/decision.md`).

## Question
Given the true signs, the generator of `sign_residual_flow` is as close to a real clip as a second signer is. Given its own plan it signs one wrong reading with
full conviction. Can one network keep several independent readings of a sentence, and commit only to what they share?

## Why it might work
On CSL-Daily, where two people sign the same sentence, they share the slow path of the hands (about two thirds of the variance of the slowest component, about a
tenth from 1.3 Hz on). A mistake in the slow part is a mistake of reading, and different readings make different mistakes. The fast part is one person's way of
signing; averaging it only blurs it.

## Method
One Qwen3-0.6B learns two readings, each with its own loss and its own clips:

- `plan`: sentence and gloss-free sign plan, flow from the laid-out sign prototypes. This is `sign_residual_flow`.
- `words`: the sentence alone, flow from noise.

When it generates, both flows run side by side. At each of the six steps the part of the clean estimate that is slower than 1 Hz is replaced by the slow part of
their mean, and each keeps its own fast part (`accord.py`). `plan` is shown.

The averaging operator is not new: Factorized Diffusion (arXiv 2404.11615) mixes frequency bands of two estimates at every step, MultiDiffusion (2302.08113)
averages estimates at every step. What is left to defend is that one network can hold readings whose errors are independent, and that the band comes from
measurements on real signers.

## How to run
```bash
python scripts/run.py --method accord_flow --data <dataset> --name <experiment> --seeds 0
# what the agreement does inside one trained network (validation, diagnosis)
python methods/accord_flow/audit/modes.py <corpus> <checkpoint> [save=<folder>]
```
`train.readings: [plan]` trains the reported method with this code; with the same seed the weights were identical after 14 + 8 steps.

## Results
| Experiment | Data | Seeds | Metric (mean ± std) | Run dir / notes |
|---|---|---|---|---|
| accord_csl_s0 | CSL val | 0 | none | killed at step 2,900 of 4,200, the machine ran out of memory; no prediction was made |
| accord_csl_s0r | CSL val, own length | 0 | Body 5.265, Hands 6.820, SiCLIP R@1 47.35 (Residual, same seed: 5.354, 6.879, 44.01) | `outputs/runs/accord_csl_s0r`; blind clips no better than Residual |
| accord_csl_s0r_plan_alone | the same weights, `agree: never` | 0 | Body 5.281, Hands 6.797, SiCLIP R@1 46.89 | `outputs/runs/accord_csl_s0r_plan_alone` |

## Known weaknesses
- It sees twice as many clips per step and needs twice as many passes as the reported method. `modes.py` therefore also runs `plan` twice from two noises.
- `train.together: true` is **not a clean control yet**: phase 2 then also sees half the clips and other loss weights (found by AGY). Do not use it before it is mended.
- When it generates, both readings start from the same noise; in training the noises are independent.
- With two separate networks the gain for the hands nearly vanishes once the motion is as large as before (CSL -0.013, PHOENIX -0.013), and How2Sign hands get
  worse (+0.087). For the body -0.065, -0.040 and -0.018 are left (`docs/slp_research/REVIEW_29.md`, section 6).

## Notes / log
- 2026-12-29: created.
- 2026-12-30: first pilot lost to a lack of memory, started again unchanged as `accord_csl_s0r`.
