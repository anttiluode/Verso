import json, glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, INK, MUTE, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE})
load = lambda pat: [json.load(open(p)) for p in sorted(glob.glob(pat))]
fig, (A, B, C) = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")

for arm, c, name, at in (("told", AQUA, "told the rules", (3.1, 80)), ("self", BLUE, "works the rules out", (7.2, 68)), ("none", ORANGE, "never sorts", (10.4, 52))):
    R = np.array([[l["right"] for l in r] for r in load(f"runs/raise_{arm}_?.json")]); t = np.arange(1, R.shape[1] + 1)
    if arm == "self": A.plot(t, R.T, color=BLUE, lw=.8, alpha=.35)
    A.plot(t, R.mean(0), color=c, lw=2.4, label=name)
A.set(xlabel="nights lived (1,500 moments each)", ylabel="true wires grown, of 96", ylim=(0, 100), xlim=(1, 14))
A.legend(frameon=False, loc="lower right"); A.set_title("Sorting experience speeds up wiring\n(thin lines: eight single lives)", loc="left", fontsize=11)

for age, c in ((0, "#84b9f3"), (4, "#519ced"), (8, "#2370cd"), (12, "#0e3d7e")):
    R = np.array([[l["B"] for l in r[age:]] for r in load(f"runs/twin_small_{age}_?.json")]).mean(0)
    B.plot(range(13), np.r_[0, R], color=c, lw=2.4, label=f"{age}")
B.set(xlabel="nights in the new world", ylabel="wires for the new world, of 72", ylim=(-2, 76), xlim=(0, 12))
B.legend(frameon=False, title="nights old at the move", loc="center left", bbox_to_anchor=(0, .72)); B.set_title("Move early and it rewires. Move late and it barely can\n(room for one world's wires)", loc="left", fontsize=11)

for arm, c, name in (("ample", AQUA, "room for both worlds"), ("forgetful", BLUE, "small, but forgets"), ("small", ORANGE, "small, remembers everything")):
    ages = (0, 4, 8, 12); R = [[r[-1]["B"] for r in load(f"runs/twin_{arm}_{a}_?.json")] for a in ages]
    off = {"ample": -.22, "forgetful": 0, "small": .22}[arm]
    for a, v in zip(ages, R): C.plot(np.full(len(v), a + off), v, "o", color=c, ms=5, alpha=.45, mew=0)
    C.plot(np.array(ages) + off, [np.mean(v) for v in R], "-", color=c, lw=2.4, label=name)
C.set(xlabel="nights old at the move", ylabel="wires for the new world after 12 nights", ylim=(-2, 76), xticks=(0, 4, 8, 12))
C.legend(frameon=False, loc="lower left"); C.set_title("The window needs both a small budget\nand a long memory", loc="left", fontsize=11)
for x in (A, B, C):
    x.grid(axis="y", color=GRID, lw=.8); x.set_axisbelow(True); x.tick_params(length=0)
    for s in ("top", "right", "left"): x.spines[s].set_visible(False)
    x.spines["bottom"].set_color("#bbbbbb")
fig.savefig("figure.png", dpi=140)
