"""Unit tests with exact or independently computed results:  python -m unittest discover tests"""
import math
import os
import sys
import unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import torch
from equiquad import DT, ControlNet, EquilibriumNet, NodeMap, gauss
from equiquad import physics as ph

torch.set_num_threads(4)
exp = torch.exp
one = lambda x, t: torch.ones_like(x + t)


def error(net, exact, a, b, fun=None):
    x = torch.linspace(a, b, 501, dtype=DT)
    u = net(x, fun=fun).reshape(-1, 501)[0]
    return float((u - exact(x)).norm() / exact(x).norm())


def dense_yang_yang(mu, c, N):
    """Pressure and density from a Gauss rule with shared nodes, written in NumPy only."""
    K = math.sqrt(2 * max(mu, 0) + 45)
    s, w = np.polynomial.legendre.leggauss(N)
    k, w = K * (s + 1) / 2, w * K / 2
    A = c / np.pi * (1 / (c * c + (k[:, None] - k) ** 2) + 1 / (c * c + (k[:, None] + k) ** 2)) * w
    e = k * k - mu
    for _ in range(40):
        f = 1 / (1 + np.exp(e))
        e = e - np.linalg.solve(np.eye(N) - A * f, e - k * k + mu + A @ np.logaddexp(0, -e))
    f = 1 / (1 + np.exp(e))
    return (w * np.logaddexp(0, -e)).sum() / np.pi, (w * f * np.linalg.solve(np.eye(N) - A * f, np.ones(N))).sum() / np.pi


class Layers(unittest.TestCase):
    def test_gauss_rule(self):
        s, w = gauss(12)
        for k in range(24):
            self.assertAlmostEqual(float((w * s ** k).sum()), 1 / (k + 1), places=14)

    def test_state_map_is_monotone_and_invertible(self):
        m = NodeMap(0.0, 1.0)
        th = m.init(neurons=[(0.5, 1e-5, 2.0), (0.0, 1e-2, 0.0)])
        q = torch.linspace(0, 1, 400, dtype=DT)
        x = m.x(q, th)[0]
        self.assertTrue(bool((x[1:] > x[:-1]).all()))
        self.assertLess(float((m.q(x, th) - q).abs().max()), 1e-10)


class Equations(unittest.TestCase):
    def test_linear_fredholm(self):
        net = EquilibriumNet((0, 1), lambda o, v, z: v[0] - (exp(o.x) + o.x - 4 / 3) - o.fredholm(lambda x, t: t + 0 * x, v[0])).run()
        self.assertLess(error(net, lambda x: x + exp(x), 0, 1), 1e-13)

    def test_fractional_integral_on_a_tensor_grid(self):
        # w(x, y) = x y solves w = x y - I_x^(1/2) w + 4 x^(3/2) y / (3 sqrt(pi)); the state map x = s^2 removes the root
        net = EquilibriumNet([(0, 1), (0, 1)], lambda o, v, z: v[0] - o.x[0] * o.x[1] + o.frac_int(v[0], 0.5, 0)
                             - 4 / 3 / math.sqrt(math.pi) * o.x[0] ** 1.5 * o.x[1], N=12, edge='left', r=2.0).finalize()
        x = torch.linspace(0, 1, 21, dtype=DT)
        self.assertLess(float((net(x, x)[0] - x[:, None] * x).abs().max()), 1e-13)

    def test_unavailable_combinations_are_refused(self):
        with self.assertRaises(ValueError):
            EquilibriumNet([(0, 1), (0, 1)], lambda o, v, z: v[0], sources=[(1.0, 1.0)])
        with self.assertRaises(ValueError):
            ControlNet((0, 1), lambda o, y, z: o.total(y[0] ** 2), lambda o, y, z: [y[0]], fields=1, constraints=1, sources=[(1.0, 1.0)])

    def test_nonlinear_volterra(self):
        net = EquilibriumNet((0, 1), lambda o, v, z: v[0] - (exp(o.x) - (exp(2 * o.x) - 1) / 2) - o.volterra(one, v[0] ** 2)).run()
        self.assertLess(error(net, exp, 0, 1), 1e-13)

    def test_abel_with_trained_exponent(self):
        net = EquilibriumNet((0, 1), lambda o, v, z: v[0] - o.x - 4 / 3 * o.x ** 1.5 + o.volterra(lambda x, t, d: d ** -0.5, v[0], source=0), sources=[(1.0, 1.0)]).run()
        self.assertLess(error(net, lambda x: x, 0, 1), 1e-12)

    def test_steep_front(self):
        k = 1e4
        ex = lambda x: torch.sin(2 * math.pi * x) + torch.sigmoid(k * (x - 0.5))
        net = EquilibriumNet((0, 1), lambda o, v, z: v[0] - (ex(o.x) - 0.25) - o.fredholm(lambda x, t: 0.5 + 0 * (x + t), v[0])).run()
        self.assertLess(error(net, ex, 0, 1), 1e-11)
        c, e, _ = net.describe()['neurons'][0]
        self.assertAlmostEqual(c, 0.5, places=5)
        self.assertLess(e, 1.5 * math.pi / k)

    def test_two_dimensions(self):
        xk = lambda x, s: x + 0 * s
        net = EquilibriumNet([(0, 1), (0, 2)], lambda o, v, z: v[0] - (o.x[0] ** 2 * o.x[1] + 4 / 9 * o.x[0])
                             + 0.5 * o.fredholm(lambda y, t: t + 0 * y, o.fredholm(xk, v[0], 0), 1), N=8).run()
        x, y = torch.linspace(0, 1, 9, dtype=DT), torch.linspace(0, 2, 9, dtype=DT)
        self.assertLess(float((net(x, y)[0] - x[:, None] ** 2 * y).abs().max()), 1e-13)

    def test_unknown_coefficient(self):
        X = torch.tensor([0, 0.25, 0.5, 0.75, 1.0], dtype=DT)
        S = lambda x: torch.cos(x) - 3 * (x ** 2 * torch.sin(x) + 2 * x * torch.cos(x) - 2 * torch.sin(x))
        net = ControlNet((0, 1), lambda o, y, z: ((o.at(y[0], X) - torch.cos(X)) ** 2).sum() / 2,
                         lambda o, y, z: [y[0] - S(o.x) - z[0] * o.volterra(lambda x, t: t ** 2 + 0 * x, y[0])],
                         1, 1, scalars=1, N=16, guess=lambda o: ([0 * o.x.n + 0.5, 0 * o.x.n], [0.5])).finalize()
        self.assertAlmostEqual(float(net.z[0]), 3.0, places=11)


class Report(unittest.TestCase):
    peak = staticmethod(lambda o, v, z: v[0] - 1 - 0.5 * o.fredholm(lambda x, t, d: 1e-3 / math.pi / (1e-6 + d ** 2), v[0], source=0))

    def test_status_when_the_tolerance_is_reached(self):
        net = EquilibriumNet((0, 1), self.peak, sources=[(1.0, 1.0)]).run(1e-8)
        q = net.report()
        self.assertEqual((q['status'], q['converged']), ('tolerance', True))
        self.assertLessEqual(q['estimate'], 1e-8)
        self.assertEqual(net.history[-1]['N'], net.N)

    def test_status_when_the_nodes_run_out(self):
        q = EquilibriumNet((0, 1), self.peak, sources=[(1.0, 1.0)]).run(1e-12, max_N=24).report()
        self.assertEqual((q['status'], q['converged']), ('node limit', False))
        self.assertGreater(q['estimate'], 1e-12)


class Physics(unittest.TestCase):
    def test_lieb_energy(self):
        lam = 0.1
        s, w = np.polynomial.legendre.leggauss(600)
        r = np.linalg.solve(np.eye(600) - lam / np.pi / (lam ** 2 + (s[:, None] - s) ** 2) * w, np.full(600, 1 / (2 * np.pi)))
        ref = (w * s ** 2 * r).sum() / (w * r).sum() ** 3
        net = ph.lieb(lam).run(1e-11)
        self.assertLess(abs(ph.lieb_observables(net, lam)['energy'] / ref - 1), 1e-11)
        self.assertLess(net.error_estimate()['estimate'], 1e-9)

    def test_capacitance_at_unit_distance(self):
        net = ph.lieb(1.0).run(1e-12)
        self.assertAlmostEqual(math.pi * ph.lieb_observables(net, 1.0)['capacitance'], 1.820784982833, places=11)

    def test_yang_yang_density(self):
        net = ph.yangyang(1.0, 1.0, N=54)
        net.fit_sources()
        q = ph.yangyang_observables(net.finalize(), 1.0)
        p, n = dense_yang_yang(1.0, 1.0, 120)
        self.assertLess(abs(q['p'] / p - 1), 1e-13)
        self.assertLess(abs(q['n'] / n - 1), 1e-13)

    def test_yang_yang_derivatives(self):
        # differences of the pressure and the density against the derivatives returned by the package
        mu, c, d = 5.0, 0.5, 1e-3
        net = ph.yangyang(mu, c, N=54).run(1e-11)
        q = ph.yangyang_observables(net, c)
        P = lambda m, g: np.array(dense_yang_yang(m, g, 400))
        dm = (8 * (P(mu + d, c) - P(mu - d, c)) - P(mu + 2 * d, c) + P(mu - 2 * d, c)) / (12 * d)
        dc = (8 * (P(mu, c + d) - P(mu, c - d)) - P(mu, c + 2 * d) + P(mu, c - 2 * d)) / (12 * d)
        for a, b in ((q['n'], dm[0]), (q['n_mu'], dm[1]), (q['pc'], dc[0]), (q['n_c'], dc[1])):
            self.assertLess(abs(a / b - 1), 1e-8)

    def test_h_function(self):
        net = ph.h_function(1.0).run(1e-12)
        x = torch.tensor([1.0, 0.5, 0.1], dtype=DT)
        ref = torch.tensor([2.907810529078606, 2.012778769997181, 1.247350442494436], dtype=DT)     # Kawabata (2016)
        self.assertLess(float((net(x)[0] - ref).abs().max()), 1e-12)


if __name__ == '__main__':
    unittest.main()
