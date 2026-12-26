"""Change the queue that chain.sh is reading, without touching what has run: the runner counts lines, so only lines after the
running one may move. usage: jobs.py show | jobs.py after <start of a line> <new line> ... | jobs.py drop <start of a line> ..."""

import os
import sys

F = "outputs/caf_improve/jobs.txt"
L = open(F).read().rstrip("\n").split("\n")
log = [x.split(" ", 3) for x in open(F + ".log").read().split("\n") if x]
now = max(i for i, x in enumerate(L) if x == next(q[3] for q in reversed(log) if q[2] == "start"))  # the line that runs, or ran last


def find(start):
    hit = [i for i, x in enumerate(L) if i >= now and x.startswith(start)]
    if len(hit) != 1:
        raise SystemExit(f"{len(hit)} waiting lines start with {start!r}")
    return hit[0]


if sys.argv[1] == "after":
    i = find(sys.argv[2])
    L[i + 1 : i + 1] = sys.argv[3:]
elif sys.argv[1] == "drop":
    for q in sys.argv[2:]:
        i = find(q)
        if i == now:
            raise SystemExit("this one is running")
        del L[i]
if sys.argv[1] != "show":
    open(F + ".new", "w").write("\n".join(L) + "\n")
    os.replace(F + ".new", F)
print("\n".join(f"{'>' if i == now else ' '} {i + 1:3d} {x[:200]}" for i, x in enumerate(L) if i >= now))
