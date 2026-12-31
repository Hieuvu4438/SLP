"""May this tab start a GPU job now? Rule of 30/12/2026 (GPU.md): one GPU process per tab; two jobs side by side only if the sum of their peaks is known and below 26 GB.

usage: gpu_turn.py --peak-mib N                 prints yes or no with the reason, exit 0 or 75
       gpu_turn.py --peak-mib N -- command ...   runs the command only on yes
Peak of another process = the larger of what it holds now and what it announced in gpu.lock; a process that has announced nothing has an unknown peak: no.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOCK = ROOT / "outputs/slp_research/lab/independent/agy/gpu.lock"
LIMIT = ((26 * 10**9) + 2**20 - 1) // 2**20  # 26 GB in MiB, the stricter reading


def smi(query: str) -> list[list[str]]:
    out = subprocess.check_output(["nvidia-smi", "-i", "0", f"--query-{query}", "--format=csv,noheader,nounits"], text=True)
    return [[q.strip() for q in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def verdict(peak: int, held: dict[int, int], told: dict[int, int], free: int) -> tuple[bool, str]:
    """held: MiB of every compute process on the card; told: announced peaks; free: MiB left"""
    reserve = max(4096, peak // 4)
    if free < peak + reserve:
        return False, f"free {free} MiB < peak {peak} + reserve {reserve}"
    unknown = [p for p in held if p not in told]
    if unknown:
        return False, f"process {unknown} holds the card and its peak is not announced"
    total = peak + sum(max(held[p], told[p]) for p in held)
    if held and total >= LIMIT:
        return False, f"sum of peaks {total} MiB >= {LIMIT} MiB (26 GB)"
    return True, f"sum of peaks {total} MiB, free {free} MiB"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--peak-mib", type=int, required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    held = {int(q[0]): int(q[1]) for q in smi("compute-apps=pid,used_memory")}
    told = {}
    if LOCK.exists() and (line := LOCK.read_text().split()):
        told[int(line[0])] = int(line[1])
    ok, why = verdict(a.peak_mib, held, told, int(smi("gpu=memory.free")[0][0]))
    print("yes:" if ok else "no:", why, flush=True)
    if not ok:
        return 75
    command = [q for q in a.command if q != "--"] if a.command[:1] == ["--"] else a.command
    if command:
        os.execvp(command[0], command)
    return 0


if __name__ == "__main__":
    sys.exit(main())
