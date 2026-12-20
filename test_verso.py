import itertools, unittest
import numpy as np
from verso.world import *
from verso.sheet import Sheet, follow, lagged, smooth


class T(unittest.TestCase):
    def test_smoother_against_every_possible_path(self):
        g = np.random.default_rng(0); ll = g.normal(size=(7, 3)); st = .9; P = np.full((3, 3), .05) + np.eye(3) * .85
        post, tot, sw = np.zeros((7, 3)), 0., 0.
        for z in itertools.product(range(3), repeat=7):
            p = np.exp(ll[np.arange(7), z].sum()) / 3 * np.prod([P[a, b] for a, b in zip(z, z[1:])])
            tot += p; post[np.arange(7), z] += p; sw += p * sum(a != b for a, b in zip(z, z[1:]))
        q, l, s = smooth(ll, st)
        np.testing.assert_allclose(q, post / tot, atol=1e-12); self.assertAlmostEqual(l, np.log(tot)); self.assertAlmostEqual(s, sw / tot)

    def test_guess_is_causal(self):
        ll = np.random.default_rng(1).normal(size=(50, 3)); a, _ = follow(ll, .95, np.ones(3) / 3)
        ll[30:] += 5 * np.random.default_rng(2).normal(size=(20, 3)); b, _ = follow(ll, .95, np.ones(3) / 3)
        np.testing.assert_array_equal(a[:31], b[:31]); self.assertFalse(np.allclose(a[31:], b[31:]))

    def test_addresses_point_at_the_true_senders(self):
        rules = make_rules(1, 3); g = np.random.default_rng(3); x, e = live(np.zeros(60, int), rules, g); X = lagged(x)
        w = address(*rules[0]); r, c = np.divmod(w, 768); y = x[3:] - e[3:] - x[2:-1] @ LOCAL.T
        np.testing.assert_allclose(y[:, r], STRENGTH * X[:, c], atol=1e-4)

    def test_a_world_without_wires_grows_none(self):
        g = np.random.default_rng(4); none = [tuple(np.empty(0, int) for _ in range(3))]
        x, _ = live(np.zeros(6000, int), none, g); s = Sheet(seed=4); s.day(x, np.zeros(6000, int)); s.night()
        self.assertLessEqual(len(s.wires), 1)

    def test_budget_is_kept(self):
        g = np.random.default_rng(5); x, _ = live(np.zeros(4000, int), make_rules(1, 5), g); s = Sheet(budget=10, seed=5)
        s.day(x, np.zeros(4000, int)); s.night(); self.assertEqual(len(s.wires), 10)


if __name__ == "__main__":
    unittest.main()
