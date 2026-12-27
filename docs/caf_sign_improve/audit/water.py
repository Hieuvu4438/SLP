"""One level for all joints and all speeds: where should a motion stay as estimated and where should it be carried to real motion?

For a Gaussian motion the output is estimate + a(f) (carried - estimate) in every joint angle d and at every frequency f. If the error
is squared and the judge of realism is free of scale (it sees the share of the real movement that is missing in every band, not
centimetres), then the best share of the way is a(f) = level / (level + L^2 S(f)): S is the spectrum of real motion, L how far a joint
angle moves the scored joints. What moves the error much (slow arms, trunk) stays as estimated, what moves it little (fast movement,
fingers) is carried; the level is the only number. The judge that measures centimetres as the error does would ask for one share
everywhere (Freirich et al. 2021): `straight_mix.py`. (CPU)
usage: water.py <corpus> <estimate in pred/> <carried in pred/> <level in cm^2/Hz> ...     writes <carried>_level<level>
       water.py <corpus> show      spectra of the training clips and what a level means for every group of joints"""

import sys
from pathlib import Path

import kit
import numpy as np
import torch

FPS, N = 25.0, 128
GROUPS = dict(trunk=slice(0, 12), arms=slice(12, 24), wrists=slice(24, 30), fingers=slice(30, 120))


def spectra(c, fk):
    """(cm^2/Hz of the scored error at N/2+1 frequencies [F,120], the frequencies) of real motion, from the training clips"""
    f = Path(f"outputs/caf_improve/water_{c}.npz")
    if not f.exists():
        d = kit.pack(c)
        x, off, rng = d["X"], d["off"], np.random.default_rng(0)
        # how far a turn by one radian moves the scored joints, in cm: mean over random real poses
        a = torch.from_numpy(kit.angles(fk, x[torch.from_numpy(rng.choice(len(x), 400, replace=False))].numpy()))
        put = lambda q: kit.joints(fk, torch.from_numpy(kit.numbers(fk, q.numpy())))  # noqa: E731
        (b0, h0), far = put(a), np.zeros(120)
        for k in range(120):
            q = a.clone()
            q[:, k] += 0.05
            b, h = put(q)
            far[k] = 100 / 0.05 * np.sqrt(float((b - b0).norm(dim=-1).mean()) ** 2 + float((h - h0).norm(dim=-1).mean()) ** 2)
        # spectrum of the angles: windows of N frames, half overlapping; the mean of a window is its slowest part and stays in
        std, win, P, n = fk.std.cpu().numpy()[:120], np.hanning(N)[:, None], 0.0, 0
        middle = x.float().mean(0).numpy()[:120]
        for i in rng.permutation(len(off) - 1)[:4000]:
            z = x[off[i] : off[i + 1], :120].numpy()
            for s in range(0, len(z) - N + 1, N // 2):
                P, n = P + np.abs(np.fft.rfft((z[s : s + N] - middle) * std * win, axis=0)) ** 2, n + 1
        P = 2 * P / n / (FPS * (win**2).sum())
        np.savez(f, S=P * far**2, far=far, hz=np.fft.rfftfreq(N, 1 / FPS), windows=n)
    z = np.load(f)
    return z["S"], z["hz"], z["far"]


def carried(x, y, level, S, hz):
    """estimate x and carried y [T,133] -> what the level asks for; the face is carried whole"""
    d, t = (y - x)[:, :120].astype(np.float64), len(x)
    n = 2 * t  # mirrored at the end, so that the two ends of a clip do not meet
    F = np.fft.rfft(np.concatenate([d, d[::-1]]), axis=0)
    f = np.fft.rfftfreq(n, 1 / FPS)
    s = np.exp(np.array([np.interp(f, hz, np.log(S[:, k] + 1e-12)) for k in range(120)]).T)
    out = y.copy()
    out[:, :120] = x[:, :120] + np.fft.irfft(F * level / (level + s), n, axis=0)[:t]
    return out.astype(np.float32)


if __name__ == "__main__":
    c, start, *rest = sys.argv[1:]
    fk = kit.fk_model()
    S, hz, far = spectra(c, fk)
    if start == "show":
        print("cm per radian: " + "  ".join(f"{g} {far[k].mean():.2f}" for g, k in GROUPS.items()))
        at = [np.argmin(np.abs(hz - q)) for q in (0, 0.2, 0.4, 0.6, 0.8, 1, 1.5, 2, 3, 4, 6, 8)]
        print("Hz      " + " ".join(f"{hz[i]:7.2f}" for i in at))
        for g, k in GROUPS.items():
            print(f"{g:8s}" + " ".join(f"{np.median(S[i, k]):7.3f}" for i in at) + "   cm^2/Hz, median of its angles")
        for level in map(float, rest):
            print(f"level {level}: share of the way")
            for g, k in GROUPS.items():
                print(f"{g:8s}" + " ".join(f"{(level / (level + S[i, k])).mean():7.2f}" for i in at))
        sys.exit()
    end, *levels = rest
    A, B = (np.load(f"outputs/caf_improve/pred/{c}_{n}.npz") for n in (start, end))
    score = kit.Scorer(c, fk)
    for q in levels:
        out = [carried(A[str(i)], B[str(i)], float(q), S, hz) for i in range(len(B.files))]
        score(f"{end}_level{q}", out)
        np.savez(f"outputs/caf_improve/pred/{c}_{end}_level{q}.npz", **{str(i): x for i, x in enumerate(out)})
