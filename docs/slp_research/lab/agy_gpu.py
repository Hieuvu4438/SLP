"""Run one local AGY PyTorch experiment if there is room on the shared GPU."""
import argparse
import fcntl
import os
import runpy
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
HOME_DIR = ROOT / "outputs/slp_research/lab/independent/agy"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peak-mib", type=int, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("script", nargs="?", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.peak_mib < 1:
        parser.error("Expected a positive peak demand")
    if not args.check and (not args.script or not args.script.resolve().is_relative_to(HOME_DIR.resolve())
                           or not args.script.is_file() or args.script.suffix != ".py"):
        parser.error(f"Use a Python experiment under {HOME_DIR}")
    HOME_DIR.mkdir(parents=True, exist_ok=True)
    with (HOME_DIR / "gpu.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("AGY GPU slot in use. Continue other work.")
            return 75
        gpu = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=uuid,memory.free",
                                       "--format=csv,noheader,nounits"], text=True)
        uuid, free = gpu.strip().split(", ")
        if os.environ.get("CUDA_VISIBLE_DEVICES", "0") not in ("0", uuid):
            parser.error("Check device visibility for this session")
        reserve = max(4096, args.peak_mib // 4)
        print(f"GPU 0 free {free} MiB, requested {args.peak_mib}, reserve {reserve}", flush=True)
        if int(free) < args.peak_mib + reserve:
            return 75
        if args.check:
            return 0
        os.environ.update(CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        import torch

        available, total = torch.cuda.mem_get_info(0)
        if available < (args.peak_mib + reserve) * 2**20:
            return 75
        torch.cuda.set_per_process_memory_fraction(args.peak_mib * 2**20 / total, 0)
        lock.seek(0)
        lock.truncate()
        lock.write(f"{os.getpid()} {args.peak_mib} {args.script}\n")
        lock.flush()
        try:
            sys.path[:0] = [str(args.script.resolve().parent), str(ROOT), str(ROOT / "src")]
            sys.argv = [str(args.script), *args.args]
            runpy.run_path(str(args.script), run_name="__main__")
        finally:
            print(f"AGY peak torch reserved {torch.cuda.max_memory_reserved() / 2**20:.1f} MiB")
            lock.truncate(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
