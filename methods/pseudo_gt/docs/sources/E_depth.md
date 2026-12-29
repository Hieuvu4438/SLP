# E. Depth of signing: who has handled it, and what stays open

28 Dec 2026. Tags as in the other notes. "Not found" = not found with the queries below, never a priority claim.

| Work | What it does about depth | What it leaves open |
|---|---|---|
| Ivashechkin, Mendez, Bowden 2023, [2308.09525](https://arxiv.org/abs/2308.09525) [full text] | **Closest prior art for the lifting step.** MLPs lift MediaPipe 2D points to joint angles and bone lengths; trained on SMILE (Swiss German signing, calibrated multi-view, about 80 % of the videos); body 1.1-1.6 cm median on SMILE; shown on PHOENIX and BOBSL by eye only | One frame at a time; no expected error; no test on another corpus with numbers; skeleton, not SMPL-X; no effect on production measured |
| MV-Sign, [2611.07811](https://arxiv.org/abs/2611.07811) [full text, note A] | Uses the side camera of How2Sign to repair hands; searches the delay in [-8, 8] frames | 40.4 % of pairs hit that border (their Table 15). Own measurement: 26 % of 70 validation films have a larger delay. Released wrists follow true depth at 0.23 |
| KEEPSIGN [2612.17011](https://arxiv.org/abs/2612.17011) [full text, note A] | Keeps depth near the first estimate during the 2D fit | Depth is only as good as the first estimate |
| SignSparK release [code, own measurement] | NLF start, everything re-optimised | Wrist depth r 0.63, explained variance 0.03 on 20 clips |
| SOKE, NSA, M3T, BLANC [full text, note A] | No depth step described | NSA wrists r 0.08-0.14, worse than constant depth |
| PIDiffSign [2607.14836](https://arxiv.org/abs/2607.14836) [seen in search and note C] | Reports that 21 % of PHOENIX hand frames in the lifted 2D data are flat in depth; another lifting of the same videos correlates at r = 0.07 | A side remark, not used to repair or to weigh references |
| TriPose [2105.06599](https://arxiv.org/abs/2105.06599) [abstract] | General humans: triangulate several views into labels, train a temporal lifter | Not signing; states that its error is bounded by its labels |

**Consequences for our claims**
- Not new: learning to lift signing from several cameras; triangulated labels for a temporal lifter.
- Not found: a test of the 3D references used by production papers with a camera they never saw; the use of public, unsynchronised, uncalibrated two-camera footage of signing as that test; the finding that adding the depth axis of a reference lowers the identification of a sentence across signers; per-axis expected error carried into the reference, the loss and the score.

**Queries (27-28 Dec 2026):** "sign language 3D pose estimation depth accuracy evaluated with second camera side view How2Sign monocular SMPL-X depth error signing"; "2D to 3D lifting sign language multi-view supervision depth transfer to monocular sign corpora PHOENIX CSL-Daily pseudo ground truth 2026"; "learned depth lifting signing 2D keypoints multi-view triangulated training ... cross-corpus transfer 3D skeleton uncertainty"; "3D human pose pseudo ground truth depth axis error front view ... unsynchronized cameras"; "MV-Sign ... temporal offset search".
