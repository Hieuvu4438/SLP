---
status: exploring   # exploring | promising | final | abandoned
created: 2026-12-27
---

# decide_average_transport

Text → SMPL-X sign motion, gloss-free. A sentence leaves much of its signing open. Each open question gets the treatment that costs least and keeps the motion real:

| What the sentence does not say | Treatment |
|---|---|
| how clearly every word is signed | told in training (cross-fitted evidence), asked for when generating |
| who signs: posture, amplitude, speed | told in training (name of the signer), the mean over all training signers is shown, with the amplitude of one |
| hand shape, arm raised or at rest | decided, every choice as often as in real signing |
| fast movement | given back by a flow that is told nothing about the sentence |
| where the hands are held (slow part) | kept from the rendering |

Design, evidence and what would refute it: [docs/01_thiet_ke.md](docs/01_thiet_ke.md). Log: [docs/02_nhat_ky.md](docs/02_nhat_ky.md).

It continues findings of `methods/plan_render_refine` (paused) and shares no code with it at run time.

## How to run

```bash
python scripts/make_sign_plans.py phoenix_smplx --out outputs/sign_plans/phoenix     # once per corpus: signs of every sentence and their evidence
python scripts/run.py --method decide_average_transport --data phoenix_smplx --name <experiment> --seeds 0,1,2
python scripts/run.py --method decide_average_transport --data phoenix_smplx --name <experiment> method.trained=<run folder> method.decode.hold=1.0
```

## Files

| File | What |
|---|---|
| `clips.py` | training clips as flat tensors, batches, signers |
| `renderer.py` | planned signs → motion on a frame-aligned time line; mean over signers; decisions about the arms |
| `hands.py` | 64 real hand shapes per hand, and the choice among them (`prices`: every shape as often as real signers show it) |
| `transport.py` | blind flow from renderings to real motion, slow part held |
| `losses.py`, `warping.py` | errors along the warping path of the benchmark |
| `length.py` | clip length from the sentence |
| `method.py` | training and generation |

## Results

Validation, predicted lengths, **one seed: a pilot, not a confirmed result**. DTW-JPE Body / Hand; signs of the sentence found by two readers (people: 61 %); FGD of two feature extractors. All tables, what is worse and the videos: [docs/03_ket_qua.md](docs/03_ket_qua.md).

| PHOENIX-2014T | Body | Hand | Signs (%) | FGD | Length ratio |
|---|---:|---:|---:|---:|---:|
| MaDiS (rerun) | 5.186 | 6.942 | 18.0 / 17.3 | 101.5 / 82.7 | 0.989 |
| SignNMFlow (rerun) | 5.173 | 6.980 | 23.4 / 24.6 | 51.2 / 40.3 | 0.991 |
| `sign_residual_flow` | 4.680 | 6.134 | 39.4 / 39.2 | 170.2 / 140.2 | 1.015 |
| this method (`dat_v1`) | 4.662 | 6.416 | 47.4 / 47.2 | 54.3 / 43.5 | 1.024 |

CSL-Daily and How2Sign: running.
