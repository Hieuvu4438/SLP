"""Show work exchanged by the two SLP sessions, or wait once for one handoff.

Only checks local files. It never starts runs, sends messages or opens a blind key.
"""
import argparse
import hashlib
import re
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


LAB = Path(__file__).resolve().parent
TZ = ZoneInfo("Asia/Ho_Chi_Minh")
STAGES = ("claude/brief", "agy/first", "agy/review", "claude/reply", "agy/check",
          "claude/blind", "agy/blind", "claude/outcome", "agy/result", "agy/next",
          "claude/decision", "claude/final", "agy/final")
AFTER = {"claude/reply": "agy/review", "agy/check": "claude/reply", "agy/result": "claude/outcome",
         "agy/blind": "claude/blind", "agy/final": "claude/final"}


def current():
    return (LAB / "ACTIVE").read_text().strip()


def revision(folder, role):
    """Hash this side's messages and the brief. Do not open any key or run data."""
    data = hashlib.sha256(folder.name.encode())
    directory = folder / role
    if directory.is_symlink():
        raise ValueError(f"Expected local directory for {role}")
    for file in [folder / "BRIEF.md", *sorted(directory.glob("*.md"))]:
        if file.is_file() and not file.is_symlink():
            content = file.read_bytes()
            if content.strip():
                data.update(file.name.encode() + b"\0" + hashlib.sha256(content).digest())
    return data.hexdigest()[:16]


def inspect(folder):
    times = {}
    for name in STAGES:
        path = folder / (name + ".md")
        if path.is_file() and not path.is_symlink() and path.read_text().strip():
            times[name] = path.stat().st_mtime_ns
    return times


def state(times, name):
    if name not in times:
        return "missing"
    if times.get(AFTER.get(name), 0) > times[name]:
        return "upstream changed"
    return "present"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("round", nargs="?", help="Optional historical round, default follows ACTIVE")
    wait = p.add_mutually_exclusive_group()
    wait.add_argument("--wait-for", choices=STAGES)
    wait.add_argument("--watch", choices=("agy", "claude"))
    p.add_argument("--after", help="Revision already read for the watched role")
    p.add_argument("--seconds", type=int, default=300)
    a = p.parse_args()
    if bool(a.watch) != bool(a.after) or (a.after and not re.fullmatch("[a-f0-9]{16}", a.after)):
        p.error("Use --watch with the 16-character revision from the previous status")
    if not 0 <= a.seconds <= 14400:
        p.error("Wait at most 14400 seconds per call")
    if a.watch and a.round:
        p.error("Omit the round to watch for a change of ACTIVE too")
    end = time.monotonic() + a.seconds
    start = a.round or current()
    while True:
        name = a.round or current()
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            p.error("Use the round name only")
        folder = LAB / name
        if folder.is_symlink() or not (folder / "BRIEF.md").is_file():
            p.error("No such round with a BRIEF.md")
        times = inspect(folder)
        rev = {role: revision(folder, role) for role in ("claude", "agy")}
        if a.watch:
            ready = rev[a.watch] != a.after
        else:
            ready = not a.wait_for or state(times, a.wait_for) == "present"
        left = end - time.monotonic()
        if ready or name != start or left <= 0:
            break
        time.sleep(min(left, 5))
    print(f"round={name} claude={rev['claude']} agy={rev['agy']}")
    if name != start:
        print("ACTIVE changed. Read the new BRIEF.md before continuing.")
    for name in STAGES:
        stamp = datetime.fromtimestamp(times[name] / 1e9, TZ).strftime("%d/%m %H:%M:%S") if name in times else "-"
        print(f"{stamp:14} {name:15} {state(times, name)}")
    return 0 if ready or folder.name != start else 1


if __name__ == "__main__":
    raise SystemExit(main())
