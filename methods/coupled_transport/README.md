---
status: abandoned
created: 2026-12-28
---

# coupled_transport

Text → 3D SMPL-X sign motion, gloss-free, self-predicted length, trained per corpus from scratch (only frozen mBART features).

**Closed on 28/12/2026: a chain of controlled negative results.** It asked whether three weak points of `decide_average_transport` can be
removed by a different transport stage and a different renderer. Validation, one seed, paired by clip:

| Idea | Outcome |
|---|---|
| Transport learned from honest pairs, four body parts that attend to each other, smooth noise, hand shapes held by how sure they are | FGD falls, but the chosen hand shapes are undone: signs −1.5 points on PHOENIX, −2.9 on CSL-Daily, Hand +0.09 on CSL-Daily. Rejected |
| The same network with pairs that hold the real hand shapes | keeps the shapes, FGD +4.6 on PHOENIX. Rejected |
| No choice of hand shapes | FGD −10 on PHOENIX, −3 on CSL-Daily; Hand +0.04 and BLEU-4 −1.8 on CSL-Daily. Rejected |
| 6D rotations, wrist-to-hand head, palm loss, heavier hands | signs +0.9 to +1.4 points, but Hand +0.05 to +0.11 and the palm direction gets worse by 1 to 2 degrees. Rejected |
| **Old renderer, 28 instead of 14 passes, average over the last quarter** (CSL-Daily) | signs +2.0 points, Hand −0.045, Body −0.026, BLEU-4 +2.3. **Kept**, now in `decide_average_transport` |

Design, hypotheses, pre-registered criteria and log: [docs/01_thiet_ke.md](docs/01_thiet_ke.md), [docs/02_nhat_ky.md](docs/02_nhat_ky.md).
