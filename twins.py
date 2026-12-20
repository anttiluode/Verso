"""Grow up in world A, move to world B at some age, stay there. Both worlds have three rules of their own.
python twins.py arm age seed [nights after the move]   arm: small (72 wires, one world's worth), ample (no limit), forgetful (72, remembers 9000 moments)"""
import json, sys
from pathlib import Path
import numpy as np
from verso.world import *
from verso.sheet import Sheet
arm, age, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); D, AFTER = 1500, int(sys.argv[4]) if len(sys.argv) > 4 else 12
rules = make_rules(6, seed + 500); g = np.random.default_rng([seed, age]); A, B = (set(np.concatenate([address(*r) for r in q]).tolist()) for q in (rules[:3], rules[3:]))
z = np.concatenate([schedule(D * age, (0, 1, 2), g), schedule(D * AFTER, (3, 4, 5), g)]); x, e = live(z, rules, g)
s = Sheet(budget=10 ** 6 if arm == "ample" else 72, remember=9000 if arm == "forgetful" else None, seed=seed); log = []
near = np.einsum("tij,ij->ti", x[2:-1][:, NEAR], np.tile([.5, .08, .08, .08, .08], (N, 1)))
for d in range(age + AFTER):
    b = slice(max(d * D, 3), (d + 1) * D); err = s.day(x[d * D:(d + 1) * D], z[d * D:(d + 1) * D]); s.night(); w = set(s.wires.tolist())
    base = float(((x[b] - near[b.start - 3:b.stop - 3]) ** 2).mean()); floor = float((e[b] ** 2).mean())
    log.append(dict(day=d + 1 - age, A=len(w & A), B=len(w & B), wrong=len(w - A - B), contexts=len(s.gain) - 1, removed=(base - err) / (base - floor)))
Path("runs").mkdir(exist_ok=True); json.dump(log, open(f"runs/{'twin' if AFTER == 12 else 'long'}_{arm}_{age}_{seed}.json", "w"))
print(arm, age, seed, "B by day", [l["B"] for l in log[age:]], "A", [l["A"] for l in log[max(age - 1, 0):]], "wrong", log[-1]["wrong"])
