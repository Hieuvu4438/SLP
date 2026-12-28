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

Validation, predicted lengths, **one seed: a pilot, not a confirmed result** (seeds 1 and 2 are queued). DTW-JPE Body / Hand, lower is better; signs of the sentence that a sign reader finds (it finds 68.8 % in the real clips of PHOENIX, 71.5 % in those of CSL-Daily); BLEU-4 of a released sign translator (Uni-Sign; 19.8 on the real clips); FGD in the features of the sign reader. MaDiS: weights released by the authors. SignNMFlow: trained again by us, it does not reach its printed numbers.

| PHOENIX-2014T | Body | Hand | Signs (%) | FGD | Length ratio |
|---|---:|---:|---:|---:|---:|
| MaDiS | 5.186 | 6.942 | 17.6 | 101.5 | 0.99 |
| SignNMFlow | 5.173 | 6.980 | 24.0 | **51.2** | 0.99 |
| `sign_residual_flow` | 4.680 | **6.134** | 39.3 | 170.2 | 1.02 |
| **this method** (`dat_v2`) | **4.629** | 6.405 | **48.3** | 53.5 | 1.02 |

| CSL-Daily | Body | Hand | Signs (%) | BLEU-4 | FGD | Length ratio |
|---|---:|---:|---:|---:|---:|---:|
| MaDiS | 5.781 | 7.650 | 14.8 | 2.7 | 44.1 | 0.82 |
| SignNMFlow | 5.719 | 7.381 | 33.3 | 12.1 | **13.4** | 0.89 |
| `sign_residual_flow` | **5.265** | **6.774** | 45.2 | 18.9 | 46.0 | 0.97 |
| **this method** (`dat_v2`) | 5.346 | 6.975 | 45.0 | **23.4** | 18.1 | 0.98 |

How2Sign with this recipe is running; `dat_v1` (half as many passes) has 6.192 / 9.665, FGD 49.3 and BLEU-4 8.0 of a translator tuned on key points (11.8 on the real clips; MaDiS 1.4, SignNMFlow 1.1, `sign_residual_flow` 1.4).

**What is worse:** Hand is behind `sign_residual_flow` on all three corpora, FGD behind SignNMFlow on PHOENIX and CSL-Daily and behind MaDiS on How2Sign. **What Body and Hand do not say:** a real clip damped to a quarter of its amplitude, which nobody can read, beats every system in both. All tables, paired differences, controls and videos: [docs/03_ket_qua.md](docs/03_ket_qua.md).
