"""A 16x16 sheet. Every column is driven by itself and its four neighbours, always. On top of that,
whichever hidden rule is running switches on that rule's own long wires: each is one sender, one
receiver, one delay. Nothing announces the rule and no two wires share an address."""
import numpy as np

n, N, L = 16, 256, 3
WIRES, STRENGTH, DWELL = 24, 0.15, 40
_i = np.arange(N).reshape(n, n)
NEAR = np.stack([_i] + [np.roll(_i, s, a) for s, a in ((1, 0), (-1, 0), (1, 1), (-1, 1))], -1).reshape(N, 5)
LOCAL = np.zeros((N, N))
for _r in range(N):
    LOCAL[_r, NEAR[_r]] = [.5, .08, .08, .08, .08]


def make_rules(count, seed):
    """Each rule: arrays (receiver, sender, delay). Senders are at least four steps away."""
    g, used, rules = np.random.default_rng(seed), set(), []
    for _ in range(count):
        R, S, D = [], [], []
        for r in g.choice(N, WIRES, replace=False):
            while True:
                s, d = int(g.integers(N)), int(g.integers(1, L + 1))
                q = np.abs(np.array(divmod(int(r), n)) - divmod(s, n))
                if np.minimum(q, n - q).sum() >= 4 and (int(r), s, d) not in used:
                    break
            used.add((int(r), s, d)); R.append(int(r)); S.append(s); D.append(d)
        rules.append(tuple(map(np.array, (R, S, D))))
    return rules


def schedule(T, allowed, g):
    """Rules last DWELL moments on average, then another allowed rule takes over."""
    z = np.empty(T, int); k = int(g.choice(allowed))
    for t in range(T):
        if len(allowed) > 1 and g.random() < 1 / DWELL:
            k = int(g.choice([a for a in allowed if a != k]))
        z[t] = k
    return z


def live(z, rules, g, start=None):
    """Frames of the sheet and the part of each frame nobody could have predicted."""
    T = len(z); x = np.zeros((T + 3, N)); x[:3] = g.normal(size=(3, N)) * 1.3 if start is None else start
    e = g.normal(size=(T, N))
    for t in range(T):
        R, S, D = rules[z[t]]
        y = LOCAL @ x[t + 2] + e[t]
        y[R] += STRENGTH * x[t + 3 - D, S]
        x[t + 3] = y
    return x[3:].astype(np.float32), e.astype(np.float32)


def address(R, S, D):
    """A wire as one number: receiver * 768 + (delay-1) * 256 + sender."""
    return np.asarray(R) * N * L + (np.asarray(D) - 1) * N + np.asarray(S)
