"""The newborn. It is born with neighbour wires only.

Day    each column predicts its next moment. Which rule is running is guessed from past surprise alone.
Night  it replays its life:
         SORT   which moments belonged together?  (hidden Markov model over the wires it has;
                context 0 is "nothing I know", neighbour wires only, and is always there)
         SPROUT inside each context, which far column, at which delay, matches what is still unexplained?
         PRUNE  a wire is worth the surprise it saved over the remembered life; the budget keeps the best
Wires that are useful at the same moments define a context, and a context makes its missing wires
easier to see.  It is never told the rules, how many there are, or when they change."""
import numpy as np
from .world import N, L, NEAR

M = N * L
BAR = np.sqrt(2 * np.log(N * M) + 4)      # a match must beat the luckiest of all ~197,000 candidates


def smooth(ll, stay, seg=250):
    """Forward-backward, with the life cut into segments that are smoothed side by side (each starts
    without a guess). Returns posteriors, log likelihood and expected number of switches."""
    T, K = ll.shape
    if K == 1: return np.ones((T, 1)), float(ll.sum()), 0.0
    n = -(-T // seg); z = np.zeros((n * seg, K)); z[:T] = ll; z = z.reshape(n, seg, K).transpose(1, 0, 2)
    top = z.max(2, keepdims=True); E = np.exp(z - top); off = (1 - stay) / (K - 1)
    a, b, total = np.empty_like(E), np.ones((n, K)), float(top.sum()); p = np.full((n, K), 1.0 / K)
    for t in range(seg):
        q = p * E[t]; s = q.sum(1, keepdims=True); a[t] = q / s; total += float(np.log(s).sum()); p = a[t] * (stay - off) + off
    g, sw = np.empty_like(E), 0.0
    for t in range(seg - 1, -1, -1):
        q = a[t] * b; g[t] = q / q.sum(1, keepdims=True)
        if t:
            c = b * E[t]; tot = ((a[t - 1] * (stay - off) + off) * c).sum(1)
            real = slice(None) if (n - 1) * seg + t < T else slice(-1)      # the last segment may be padded
            sw += float((1 - (a[t - 1] * c).sum(1) * stay / tot)[real].sum())
            b = off * c.sum(1, keepdims=True) + (stay - off) * c; b /= b.max(1, keepdims=True)
    return g.transpose(1, 0, 2).reshape(-1, K)[:T], total, sw


def follow(ll, stay, p):
    """Causal guess for each moment, made before that moment is seen."""
    T, K = ll.shape; out = np.ones((T, K)); off = (1 - stay) / max(K - 1, 1)
    if K == 1: return out, p
    E = np.exp(ll - ll.max(1, keepdims=True))
    for t in range(T):
        p = p * (stay - off) + off; out[t] = p; p = p * E[t]; p = p / p.sum()
    return out, p


def lagged(x):
    """Row t: everything a wire could carry into moment t (t >= 3)."""
    return np.concatenate([x[2:-1], x[1:-2], x[:-3]], 1)


class Sheet:
    def __init__(self, budget=10 ** 6, sort="self", remember=None, seed=0):
        self.budget, self.sort, self.remember = budget, sort, remember
        self.g = np.random.default_rng(seed)
        self.local = np.tile([.5, 0, 0, 0, 0], (N, 1))
        self.wires = np.empty(0, int)            # addresses
        self.gain = np.zeros((1, 0))             # strength of each wire in each context
        self.stay, self.p = 0.95, np.ones(1)
        self.x = np.empty((0, N), np.float32); self.z = np.empty(0, int)

    # ---------------------------------------------------------------- prediction
    def _split(self, x):
        X, y = lagged(x), x[3:]
        e = y - np.einsum("tij,ij->ti", X[:, NEAR], self.local)
        return X, y, e

    def _evidence(self, e, X):
        """What each wire carried, times what its receiver failed to predict."""
        r, c = np.divmod(self.wires, M); A = X[:, c].astype(np.float32)
        i, j = np.nonzero(np.triu(r[:, None] == r[None], 1))      # wires that share a receiver
        return A * e[:, r].astype(np.float32), A * A, A[:, i] * A[:, j], i, j

    @staticmethod
    def _loglik(ev, gain):
        """Log likelihood of every moment under every context, relative to "nothing I know"."""
        B, A2, C, i, j = ev; g = gain.T.astype(np.float32)
        return (B @ g - .5 * (A2 @ (g * g)) - C @ (g[i] * g[j])).astype(float)

    def day(self, x, z=None):
        """Live through new frames. Returns squared surprise per column and moment."""
        prev = self.x[-3:] if len(self.x) else x[:3]
        full = np.concatenate([prev, x]) if len(self.x) else x
        X, y, e = self._split(full)
        ll = self._loglik(self._evidence(e, X), self.gain)
        if self.sort == "told":                  # ceiling: the true rule is given
            K = len(self.gain); q = np.zeros((len(e), K)); zz = z[-len(e):] + 1; q[np.arange(len(e)), np.where(zz < K, zz, 0)] = 1
        else:
            q, self.p = follow(ll, self.stay, self.p)
        r, c = np.divmod(self.wires, M); P = np.zeros((N, len(e)))
        if len(c): np.add.at(P, r, (X[:, c] * (q @ self.gain)).T)
        s = float(((e - P.T) ** 2).mean())
        self.x = np.concatenate([self.x, x]); self.z = np.concatenate([self.z, z])
        if self.remember: self.x, self.z = self.x[-self.remember:], self.z[-self.remember:]
        return s

    # ---------------------------------------------------------------- night
    def night(self, rounds=2):
        X, y, _ = self._split(self.x); T = len(y)
        for _ in range(rounds):
            if self.sort == "none":
                q = np.ones((T, 1)); self.gain = np.zeros((1, len(self.wires)))
            elif self.sort == "told":
                q = np.eye(self.z.max() + 2)[self.z[3:] + 1]
            else:
                q = self._sort(X, y)
            old = self.wires; self._sprout(X, y, q)
            if len(old) == len(self.wires) and (old == self.wires).all(): break
        if self.sort == "self":                  # wake up with a guess about now
            e = self._split(self.x[-400:]); self.p = follow(self._loglik(self._evidence(e[2], e[0]), self.gain), self.stay, np.full(len(self.gain), 1 / len(self.gain)))[1]

    def _em(self, ev, gain, stay, steps):
        for _ in range(steps):
            q, l, sw = smooth(self._loglik(ev, gain), stay)
            stay = float(np.clip(1 - (sw + 1) / (len(q) + 20), .8, .999)); q = q.astype(np.float32)
            gain = ((q.T @ ev[0]) / (q.T @ ev[1] + 30)).astype(float); gain[0] = 0
        q, l, _ = smooth(self._loglik(ev, gain), stay)
        return gain, stay, q, l - .5 * np.log(len(q)) * gain[1:].size

    def _sort(self, X, y):
        e = y - np.einsum("tij,ij->ti", X[:, NEAR], self.local); W = len(self.wires)
        if W < 2:
            self.gain = np.zeros((1, W)); return np.ones((len(y), 1))
        ev = self._evidence(e, X); best = self._em(ev, self.gain, self.stay, 6)
        for _ in range(4):                       # is there one more kind of moment than it thought?
            tries = []
            for w in self.g.choice(W, min(5, W), replace=False):
                u = np.convolve(ev[0][:, w], np.ones(31) / 31, "same"); u *= np.sign(u.mean())
                u *= .2 + best[2][:, 0]          # ask mostly about what it does not know
                m = u > np.quantile(u, .85)
                new = ev[0][m].sum(0) / (ev[1][m].sum(0) + 30)
                tries.append(self._em(ev, np.vstack([best[0], new]), best[1], 12))
            t = max(tries, key=lambda b: b[3]); t = self._em(ev, t[0], t[1], 10)
            if t[3] <= best[3]: break
            best = t
        keep = [0] + [k for k in range(1, len(best[0])) if best[2][:, k].sum() > 100]
        self.gain, self.stay, q, _ = self._em(ev, best[0][keep], best[1], 3)
        return q

    def _sprout(self, X, y, q):
        """Grow, refit and prune. A wire exists once; each context has its own strength for it."""
        hard = q.argmax(1); sure = q.max(1) > .7; found, K = {}, q.shape[1]; num = np.zeros((N, 5)); den = 0
        for k in range(K):
            t = np.flatnonzero((hard == k) & sure); m = len(t)
            if m < 200: continue
            Xk, yk = X[t], y[t]; G = (Xk.T @ Xk).astype(float) / m; H = (Xk.T @ yk).astype(float) / m; V = (yk.astype(float) ** 2).mean(0)
            for i in range(N):
                S = list(NEAR[i])
                while True:
                    w = np.linalg.solve(G[np.ix_(S, S)], np.c_[G[S], H[S, i]])
                    v = np.diag(G) - np.einsum("ij,ij->j", G[S], w[:, :-1]); c = H[:, i] - G[:, S] @ w[:, -1]
                    s2 = V[i] - H[S, i] @ w[:, -1]; r = np.abs(c) / np.sqrt(np.maximum(v, 1e-9) * s2); r[S] = 0; j = int(r.argmax())
                    if r[j] * np.sqrt(m) < BAR or len(S) > 12: break
                    S.append(j)
                num[i] += m * w[:5, -1]
                if len(S) > 5:
                    P = np.linalg.inv(G[np.ix_(S, S)])
                    for a, j in enumerate(S[5:], 5):
                        b = w[a, -1]; found.setdefault(i * M + j, {})[k] = (b, .5 * m * b * b / (P[a, a] * s2))
            den += m
        if den: self.local = num / den
        worth = {a: sum(v for _, v in d.values()) for a, d in found.items()}
        keep = sorted(sorted(worth, key=worth.get, reverse=True)[:self.budget])
        self.wires = np.array(keep, int); self.worth = np.array([worth[a] for a in keep])
        self.gain = np.zeros((K, len(keep)))
        for w, a in enumerate(keep):
            for k, (b, _) in found[a].items(): self.gain[k, w] = b
        self.gain[0] *= self.sort == "none"      # what it finds in "nothing I know" waits for sorting
        if self.sort == "self" and K == 1:
            self.gain = np.zeros((1, len(keep)))
