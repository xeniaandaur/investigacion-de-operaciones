import math
import numpy as np
import pytest

from ssvsa.mcda import critic_weights, normalize_minmax, saw, topsis, rank_desc
from ssvsa.sensitivity import reweight, smaa, one_at_a_time
from ssvsa.stats import holm, kendall_exact
from ssvsa.verify import X3, check_against_pymcdm, check_properties, rank_reversal_drop_one


def hand_critic_3x3():
    """Desarrollo explícito con bucles, independiente de la versión vectorizada."""
    X = X3
    m, n = X.shape
    Z = [[(X[i][j] - min(X[:, j])) / (max(X[:, j]) - min(X[:, j])) for j in range(n)] for i in range(m)]
    Z = np.array(Z)
    sig = []
    for j in range(n):
        mu = sum(Z[:, j]) / m
        sig.append(math.sqrt(sum((Z[i, j] - mu) ** 2 for i in range(m)) / (m - 1)))
    def corr(a, b):
        ma, mb = sum(a) / m, sum(b) / m
        num = sum((a[i] - ma) * (b[i] - mb) for i in range(m))
        return num / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((x - mb) ** 2 for x in b))
    C = [sig[j] * sum(1 - corr(Z[:, j], Z[:, k]) for k in range(n)) for j in range(n)]
    return np.array(C) / sum(C)


def test_hand_3x3_critic():
    # Z = [[0, .5, 0], [.5, 0, 1], [1, 1, .5]]; sigma = (.5, .5, .5)
    # rho12 = .5, rho13 = .5, rho23 = -.5 -> C = .5*(0+.5+.5)=.5, .5*(.5+0+1.5)=1, 1 -> w = (.2,.4,.4)
    w = critic_weights(X3)
    np.testing.assert_allclose(w, [0.2, 0.4, 0.4], atol=1e-12)
    np.testing.assert_allclose(w, hand_critic_3x3(), atol=1e-12)


def test_hand_3x3_saw():
    s = saw(X3, [0.2, 0.4, 0.4])
    # S = Z @ w = (0+.2+0, .1+0+.4, .2+.4+.2)
    np.testing.assert_allclose(s, [0.2, 0.5, 0.8], atol=1e-12)


def test_pymcdm_agreement():
    rng = np.random.default_rng(1)
    for _ in range(50):
        X = rng.uniform(1, 100, size=(rng.integers(4, 12), 5))
        assert check_against_pymcdm(X)["ok"]
    assert check_against_pymcdm(X3)["ok"]


def test_properties_and_dominance():
    rng = np.random.default_rng(2)
    X = rng.uniform(1, 100, size=(8, 5))
    X[7] = X[0] + 1  # 7 domina a 0
    w = critic_weights(X)
    for f in (topsis, saw):
        assert check_properties(X, w, f(X, w))["ok"]


def test_reweight():
    w = np.array([.2, .3, .5])
    v = reweight(w, 0, .6)
    assert abs(v.sum() - 1) < 1e-12 and v[0] == .6
    np.testing.assert_allclose(v[1] / v[2], .3 / .5)


def test_smaa_rows_sum_one():
    rng = np.random.default_rng(3)
    X = rng.uniform(1, 100, size=(5, 5))
    r = smaa(X, topsis, n_samples=500, seed=1)
    np.testing.assert_allclose(r["acceptability"].sum(axis=1), 1)
    np.testing.assert_allclose(r["acceptability"].sum(axis=0), 1)


def test_kendall_exact_identity():
    r = kendall_exact([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert abs(r["tau"] - 1) < 1e-12 and abs(r["p"] - 2 / 120) < 1e-12


def test_holm():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_one_at_a_time_contains_base():
    rng = np.random.default_rng(4)
    X = rng.uniform(1, 100, size=(6, 5))
    w = critic_weights(X)
    _, out = one_at_a_time(X, w, topsis)
    for j, d in out.items():
        lo, hi = d["stable_range"]
        assert lo <= w[j] + 0.005 and hi >= w[j] - 0.005


def test_hand_3x3_topsis():
    w = [0.2, 0.4, 0.4]
    X = X3
    m, n = X.shape
    norms = [math.sqrt(sum(X[i][j] ** 2 for i in range(m))) for j in range(n)]
    V = [[w[j] * X[i][j] / norms[j] for j in range(n)] for i in range(m)]
    best = [max(V[i][j] for i in range(m)) for j in range(n)]
    worst = [min(V[i][j] for i in range(m)) for j in range(n)]
    cc = []
    for i in range(m):
        dp = math.sqrt(sum((V[i][j] - best[j]) ** 2 for j in range(n)))
        dn = math.sqrt(sum((V[i][j] - worst[j]) ** 2 for j in range(n)))
        cc.append(dn / (dp + dn))
    np.testing.assert_allclose(topsis(X3, w), cc, atol=1e-12)


def test_critic_dispersion_bound_m3():
    """Con m = 3 y min-máx, sigma_j está en [1/2, 1/sqrt(3)] (ec. 2c)."""
    from ssvsa.mcda import critic_weights
    rng = np.random.default_rng(7)
    for _ in range(500):
        X = rng.lognormal(size=(3, 5))
        _, parts = critic_weights(X, return_parts=True)
        assert np.all(parts["sigma"] >= 0.5 - 1e-12) and np.all(parts["sigma"] <= 1 / np.sqrt(3) + 1e-12)
        # la variante vectorial comparte las correlaciones y solo cambia sigma
        _, pv = critic_weights(X, return_parts=True, normalization="vector")
        assert np.allclose(parts["rho"], pv["rho"])


def test_m2_saw_tie():
    """Con m = 2, CRITIC + SAW min-máx asigna 0,5 a ambas alternativas si no hay dominancia."""
    rng = np.random.default_rng(11)
    n_checked = 0
    for _ in range(500):
        X = rng.lognormal(size=(2, 5))
        if np.all(X[0] >= X[1]) or np.all(X[1] >= X[0]):
            continue
        s = saw(X, critic_weights(X))
        np.testing.assert_allclose(s, [0.5, 0.5], atol=1e-12)
        n_checked += 1
    assert n_checked > 100
