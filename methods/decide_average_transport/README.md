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

None yet. Nothing here has been run on more than a few clips.
