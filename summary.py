"""Print every number used in the README from the saved lives."""
import json, glob, numpy as np
load = lambda p: [json.load(open(f)) for f in sorted(glob.glob(p))]
for a in ("none", "self", "told"):
    R = load(f"runs/raise_{a}_?.json"); f = lambda k: np.array([[l[k] for l in r] for r in R])
    n = lambda q: [next((i + 1 for i, v in enumerate(r) if v >= 96 * q), None) for r in f("right")]
    print(a, len(R), "right", f("right").mean(0).round(0).astype(int).tolist(), "wrong end", f("wrong")[:, -1].mean(), "removed last 3", f("removed")[:, -3:].mean().round(3), "night of 90%", n(.9), "contexts", f("contexts")[:, -1].tolist())
for a in ("small", "ample", "forgetful"):
    for g in (0, 4, 8, 12):
        R = load(f"runs/twin_{a}_{g}_?.json"); f = lambda k: np.array([[l[k] for l in r[g:]] for r in R])
        print(a, g, len(R), "B", f("B").mean(0).round(0).astype(int).tolist(), "each", f("B")[:, -1].tolist(), "A end", f("A")[:, -1].mean().round(1), "wrong", f("wrong")[:, -1].max(), "removed", f("removed")[:, -3:].mean().round(2))
for g in (8, 12):
    for r in load(f"runs/long_small_{g}_?.json"): print("long", g, [l["B"] for l in r[g:]])
