"""Raise one sheet. python raise_one.py sort seed days  (sort: self | none | told)"""
import json, sys, time
from pathlib import Path
import numpy as np
from verso.world import *
from verso.sheet import Sheet
sort, seed, days = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); D, RULES = 1500, 4
rules = make_rules(RULES, seed); g = np.random.default_rng(seed + 10 ** 6); z = schedule(D * days, range(RULES), g); x, e = live(z, rules, g)
true = np.concatenate([address(*r) for r in rules]); s, t0, log = Sheet(sort=sort, seed=seed), time.time(), []
near = np.einsum("tij,ij->ti", x[2:-1][:, NEAR], np.tile([.5, .08, .08, .08, .08], (N, 1)))
for d in range(days):
    a = slice(d * D, (d + 1) * D); err = s.day(x[a], z[a]); s.night()
    b = slice(max(d * D, 3), (d + 1) * D); base = float(((x[b] - near[b.start - 3:b.stop - 3]) ** 2).mean()); floor = float((e[b] ** 2).mean())
    hit = np.isin(s.wires, true).sum()
    log.append(dict(moments=(d + 1) * D, removed=(base - err) / (base - floor), right=int(hit), wrong=int(len(s.wires) - hit), contexts=len(s.gain) - 1, stay=s.stay))
    print(sort, seed, log[-1]["moments"], f'surprise removed {log[-1]["removed"]:.2f} right {hit}/96 wrong {len(s.wires)-hit} contexts {len(s.gain)-1} stay {s.stay:.3f} {time.time()-t0:.0f}s', flush=True)
Path("runs").mkdir(exist_ok=True); json.dump(log, open(f"runs/raise_{sort}_{seed}.json", "w"))
