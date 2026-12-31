---
status: abandoned   # exploring | promising | final | abandoned
created: 2026-12-30
---

# hidden_plan_flow

Closed (30/12/2026): hiding the whole plan (M0) gives -0.026 / -0.025 on CSL-Daily, below the threshold; a phase 2 on predicted plans only (B0) gives -0.038 / -0.018 (`docs/slp_research/lab/obey/claude/decision.md`).

## Hypothesis
In training the plan of signs is always right, so the sentence is superfluous and the network stops reading it. On CSL-Daily validation another sentence costs the
reported method 0.21 / 0.24 (Body / Hands), another plan 1.14 / 2.05, while only 57 % of the signs of a predicted plan are right (`docs/slp_research/audit29/lean.py`).
A network that at times has to sign without the plan keeps reading, and signs better with the plan too.

## Method
The reported network (`sign_residual_flow`) at the same cost in training and in use. In training a part of the plan is hidden. A hidden token is not told its sign, starts
from noise and is said by a last layer of its own, taken from V23. In use nothing is hidden.

- `train.hide`: `clip` (all or nothing), `sign` (every sign by itself), `never` (the reported method, bit for bit).
- `train.keeps`: what a hidden sign still gives, `nothing`, `names` or `moulds`. For the question which channel makes the network deaf.
- `hide: all` signs from the sentence alone: no plan, no prototypes.

Hiding a condition in training is known (classifier-free guidance, ControlNet). What is asked here, and what is decided next: `docs/slp_research/lab/obey/`.

## How to run
```bash
python scripts/run.py --method hidden_plan_flow --data <dataset> --name <experiment> --seeds 0
```
It needs the plans of the reported method and the V23 checkpoint and codec of `outputs/chereme_anchor_flow`.

## Results
| Experiment | Data | Seeds | Metric (mean ± std) | Run dir / notes |
|---|---|---|---|---|

## Known weaknesses
- **`hide: sign` leaks and must not be used yet** (found by AGY, 30/12/2026): the pass that reads the plan sees all signs, so the anchor of a visible sign knows its hidden neighbour. `hide: clip` is clean.
- In phase 2 of CSL-Daily the matching loss leaves out clips that are shown another planner's plan, so there hidden clips weigh 2/3 of it. The DTW loss is even.
- Closest known work: Representation Mixing (1811.07240) and PnG BERT (2106.07271) hide a part of the phonemes next to the letters, classifier-free guidance and ControlNet hide a condition.

## Notes / log
- 2026-12-30: created.
