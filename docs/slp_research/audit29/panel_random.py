"""panel.py with a coin of its own for every clip: its sides alternate, so one recognised clip would give away all the others. Same clips, same picture, same options.
usage: as panel.py"""
import importlib.util
import secrets
import sys

at = ".claude/skills/slp-research/scripts/panel.py"
spec = importlib.util.spec_from_file_location("panel", at)
panel = importlib.util.module_from_spec(spec)
sys.modules["panel"] = panel
spec.loader.exec_module(panel)
clips = panel.select
panel.select = lambda *a, **k: [(j, i, secrets.randbelow(2)) for j, i, _ in clips(*a, **k)]  # the sides are written to key.json
panel.main()
