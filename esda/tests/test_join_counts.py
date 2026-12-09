import numpy as np
import pytest
from libpysal import graph
from libpysal.weights.util import lat2W

from ..join_counts import Join_Counts

parametrize_w = pytest.mark.parametrize(
    "w",
    [
        lat2W(4, 4),
        graph.Graph.from_W(lat2W(4, 4)),
    ],
    ids=["W", "Graph"],
)


class TestJoinCounts:
    """Unit test for Join Counts"""

    def setup_method(self):
        self.y = np.ones(16)
        self.y[0:8] = 0

    @parametrize_w
    def test_default(self, w):
        """Test method"""
        np.random.seed(12345)
        jc = Join_Counts(self.y, w)
        np.testing.assert_allclose(jc.bb, 10.0)
        np.testing.assert_allclose(jc.bw, 4.0)
        np.testing.assert_allclose(jc.ww, 10.0)
        np.testing.assert_allclose(jc.autocorr_neg, 4.0)  # jc.bw
        np.testing.assert_allclose(jc.autocorr_pos, 20.0)
        np.testing.assert_allclose(jc.J, 24.0)
        np.testing.assert_allclose(len(jc.sim_bb), 999)
        np.testing.assert_allclose(jc.p_sim_bb, 0.0030000000000000001)
        np.testing.assert_allclose(np.mean(jc.sim_bb), 5.5465465465465469)
        np.testing.assert_allclose(np.max(jc.sim_bb), 10.0)
        np.testing.assert_allclose(np.min(jc.sim_bb), 0.0)
        np.testing.assert_allclose(len(jc.sim_bw), 999)
        np.testing.assert_allclose(jc.p_sim_bw, 1.0)
        np.testing.assert_allclose(np.mean(jc.sim_bw), 12.811811811811811)
        np.testing.assert_allclose(np.max(jc.sim_bw), 24.0)
        np.testing.assert_allclose(np.min(jc.sim_bw), 7.0)
        # Pearson X^2 without Yates' correction (GH506)
        np.testing.assert_allclose(10.666666666666666, jc.chi2)
        np.testing.assert_allclose(0.008, jc.p_sim_chi2)
        np.testing.assert_allclose(1.0, jc.p_sim_autocorr_neg)
        np.testing.assert_allclose(0.001, jc.p_sim_autocorr_pos)
        np.testing.assert_allclose(jc.z_bb, 3.21693708526081)
        np.testing.assert_allclose(jc.p_z_bb, 0.0006478350401503838)
        np.testing.assert_allclose(jc.z_bw, -3.804662944690303)
        np.testing.assert_allclose(jc.p_z_bw, 0.9999290012936426)


def _irregular_w():
    """Small irregular W with varied degrees and one island."""
    from libpysal.weights import W

    neighbors = {
        0: [1, 2, 3],
        1: [0, 2],
        2: [0, 1, 3, 4],
        3: [0, 2, 5],
        4: [2, 5, 6],
        5: [3, 4, 6, 7],
        6: [4, 5],
        7: [5],
        8: [],
    }
    with pytest.warns(UserWarning, match="island"):
        return W(neighbors)


def _exact_moments(w, n1):
    """Exact mean/variance of BB and BW over all colourings with n1 blacks."""
    from itertools import combinations

    a = w.sparse.toarray() if hasattr(w, "sparse") else w.sparse
    a = (np.asarray(a) != 0).astype(float)
    n = a.shape[0]
    combos = list(combinations(range(n), n1))
    x = np.zeros((len(combos), n))
    for row, idx in enumerate(combos):
        x[row, list(idx)] = 1
    bb = 0.5 * np.einsum("ki,ij,kj->k", x, a, x)
    ww = 0.5 * np.einsum("ki,ij,kj->k", 1 - x, a, 1 - x)
    bw = 0.5 * a.sum() - bb - ww
    return bb.mean(), bb.var(), bw.mean(), bw.var()


class TestJoinCountsNormal:
    """Cliff-Ord normal approximation under nonfree sampling (GH506)."""

    @pytest.mark.parametrize(
        "w, n1",
        [
            (lat2W(4, 4), 8),
            (graph.Graph.from_W(lat2W(4, 4)), 8),
            (lat2W(4, 4), 3),
            (lat2W(3, 5, rook=False), 6),
        ],
        ids=["W-lattice", "Graph-lattice", "W-lattice-n1=3", "W-queen-3x5"],
    )
    def test_moments_match_exact_enumeration(self, w, n1):
        n = w.n
        y = np.zeros(n)
        y[:n1] = 1
        jc = Join_Counts(y, w, permutations=0)
        ebb, vbb, ebw, vbw = _exact_moments(w, n1)
        np.testing.assert_allclose(jc.ebb, ebb)
        np.testing.assert_allclose(jc.vbb, vbb)
        np.testing.assert_allclose(jc.ebw, ebw)
        np.testing.assert_allclose(jc.vbw, vbw)

    @pytest.mark.parametrize("as_graph", [False, True], ids=["W", "Graph"])
    def test_moments_irregular_with_island(self, as_graph):
        w = _irregular_w()
        y = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1])
        ebb, vbb, ebw, vbw = _exact_moments(w, int(y.sum()))
        if as_graph:
            w = graph.Graph.from_W(w)
        jc = Join_Counts(y, w, permutations=0)
        np.testing.assert_allclose(jc.ebb, ebb)
        np.testing.assert_allclose(jc.vbb, vbb)
        np.testing.assert_allclose(jc.ebw, ebw)
        np.testing.assert_allclose(jc.vbw, vbw)

    @parametrize_w
    def test_z_and_p(self, w):
        from scipy.stats import norm

        y = np.ones(16)
        y[0:8] = 0
        jc = Join_Counts(y, w, permutations=0)
        # E[BB] = 0.5 * S0 * n1(n1-1) / (n(n-1)) = 24 * 56 / 240
        np.testing.assert_allclose(jc.ebb, 5.6)
        # E[BW] = S0 * n1 * n2 / (n(n-1)) = 48 * 64 / 240
        np.testing.assert_allclose(jc.ebw, 12.8)
        np.testing.assert_allclose(jc.z_bb, (jc.bb - jc.ebb) / np.sqrt(jc.vbb))
        np.testing.assert_allclose(jc.z_bw, (jc.bw - jc.ebw) / np.sqrt(jc.vbw))
        # one-sided (greater), matching p_sim_bb / p_sim_bw
        np.testing.assert_allclose(jc.p_z_bb, norm.sf(jc.z_bb))
        np.testing.assert_allclose(jc.p_z_bw, norm.sf(jc.z_bw))
        assert jc.p_z_bb < 0.01
        assert jc.p_z_bw > 0.99

    @parametrize_w
    def test_chi2_is_uncorrected_pearson(self, w):
        from scipy.stats import chi2_contingency

        y = np.ones(16)
        y[0:8] = 0
        jc = Join_Counts(y, w, permutations=0)
        expected = chi2_contingency(jc.crosstab.values, correction=False)[0]
        np.testing.assert_allclose(jc.chi2, expected)

    @pytest.mark.parametrize("attr", ["chi2_p", "chi2_dof", "sim_autocorr_chi2"])
    def test_deprecated_attributes_warn(self, attr):
        y = np.ones(16)
        y[0:8] = 0
        np.random.seed(12345)
        jc = Join_Counts(y, lat2W(4, 4), permutations=99)
        with pytest.warns(FutureWarning, match=attr):
            getattr(jc, attr)
