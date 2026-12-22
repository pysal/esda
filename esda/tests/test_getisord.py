import libpysal
import numpy as np
import pytest
from libpysal.common import ATOL, RTOL
from libpysal.weights.distance import DistanceBand

from .. import getisord

POINTS = np.array([(10, 10), (20, 10), (40, 10), (15, 20), (30, 20), (30, 30)])

parametrize_w = pytest.mark.parametrize(
    "w",
    [
        DistanceBand(POINTS, threshold=15),
        libpysal.graph.Graph.from_W(DistanceBand(POINTS, threshold=15)),
    ],
    ids=["W", "Graph"],
)


def test_g_local_legacy_crand_deprecated():
    np.random.seed(12345)

    points = [(10, 10), (20, 10), (40, 10), (15, 20), (30, 20), (30, 30)]
    w = DistanceBand(points, threshold=15)
    y = np.array([2, 3, 3.2, 5, 8, 7])

    with pytest.WARN_ALT_HYPOTHESIS_DEPR:
        gl = getisord.G_Local(y, w, transform="B", permutations=99)

    with pytest.warns(
        DeprecationWarning,
        match=r"G_Local\.__crand is deprecated",
    ):
        gl._G_Local__crand(keep_simulations=False)


class TestGetisG:
    def setup_method(self):
        self.y = np.array([2, 3, 3.2, 5, 8, 7])
        np.random.seed(10)

    @parametrize_w
    def test_default(self, w):
        g = getisord.G(self.y, w)
        np.testing.assert_allclose(g.G, 0.55709779, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(g.p_norm, 0.172936, rtol=RTOL, atol=ATOL)


class TestGLocal:
    def setup_method(self):
        self.y = np.array([2, 3, 3.2, 5, 8, 7])
        np.random.seed(10)

    @parametrize_w
    def test_binary(self, w):
        with pytest.WARN_ALT_HYPOTHESIS_DEPR:
            lg = getisord.G_Local(self.y, w, transform="B", seed=10)
        np.testing.assert_allclose(lg.Zs[0], -1.0136729, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(lg.p_sim[0], 0.102, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(lg.p_z_sim[0], 0.153923, rtol=RTOL, atol=ATOL)

    @parametrize_w
    def test_row_standardized(self, w):
        with pytest.WARN_ALT_HYPOTHESIS_DEPR:
            lg = getisord.G_Local(self.y, w, transform="R", seed=10)
        np.testing.assert_allclose(lg.Zs[0], -1.0136729, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(lg.p_sim[0], 0.102, rtol=RTOL, atol=ATOL)

    @parametrize_w
    def test_row_standardized_z_matches_binary(self, w):
        # Rescaling a row of weights rescales the local sum and its standard
        # deviation alike, so the z-values cannot depend on the transform.
        lg_b = getisord.G_Local(
            self.y, w, transform="B", permutations=0, alternative="two-sided"
        )
        lg_r = getisord.G_Local(
            self.y, w, transform="R", permutations=0, alternative="two-sided"
        )
        np.testing.assert_allclose(lg_r.Zs, lg_b.Zs, rtol=RTOL, atol=ATOL)

    @parametrize_w
    def test_star_binary(self, w):
        with pytest.WARN_ALT_HYPOTHESIS_DEPR:
            lg = getisord.G_Local(self.y, w, transform="B", star=True, seed=10)
        np.testing.assert_allclose(lg.Zs[0], -1.39727626, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(lg.p_sim[0], 0.102, rtol=RTOL, atol=ATOL)

    @parametrize_w
    @pytest.mark.xfail(
        reason="Intermittently does not warn for W param; reason unknown; see gh#331"
    )
    def test_star_row_standardized_warning(self, w):
        with (
            pytest.WARN_ALT_HYPOTHESIS_DEPR,
            pytest.warns(UserWarning, match="Gi\\* requested, but"),
        ):
            getisord.G_Local(self.y, w, transform="R", star=True, seed=10)

    @parametrize_w
    @pytest.mark.xfail(
        reason="Intermittently does not warn for W param; reason unknown; see gh#331"
    )
    def test_star_row_standardized_values(self, w):
        with (
            pytest.WARN_ALT_HYPOTHESIS_DEPR,
            pytest.warns(UserWarning, match="Gi\\* requested, but"),
        ):
            lg = getisord.G_Local(self.y, w, transform="R", star=True, seed=10)
        np.testing.assert_allclose(lg.Zs[0], -1.39727626, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(lg.p_sim[0], 0.102, rtol=RTOL, atol=ATOL)
