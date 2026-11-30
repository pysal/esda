import libpysal
import numpy as np
import pytest

from esda.geary_local_mv import Geary_Local_MV

parametrize_w = pytest.mark.parametrize(
    "w",
    [
        libpysal.io.open(libpysal.examples.get_path("stl.gal")).read(),
        libpysal.graph.Graph.from_W(
            libpysal.io.open(libpysal.examples.get_path("stl.gal")).read()
        ),
    ],
    ids=["W", "Graph"],
)


class TestGearyLocalMV:
    def setup_method(self):
        f = libpysal.io.open(libpysal.examples.get_path("stl_hom.txt"))
        self.y1 = np.array(f.by_col["HR8893"])
        self.y2 = np.array(f.by_col["HC8488"])

    @parametrize_w
    def test_defaults(self, w):
        lG_mv = Geary_Local_MV(connectivity=w, rng=100).fit([self.y1, self.y2])
        np.testing.assert_allclose(lG_mv.localG[0], 0.4096931479581422)
        np.testing.assert_allclose(lG_mv.p_sim[0], 0.205)

    @parametrize_w
    def test_rng_reproducible(self, w):
        a = Geary_Local_MV(connectivity=w, permutations=99, rng=7).fit(
            [self.y1, self.y2]
        )
        b = Geary_Local_MV(connectivity=w, permutations=99, rng=7).fit(
            [self.y1, self.y2]
        )
        np.testing.assert_array_equal(a.Gs, b.Gs)
        np.testing.assert_array_equal(a.p_sim, b.p_sim)

    @parametrize_w
    def test_rng_generator(self, w):
        a = Geary_Local_MV(
            connectivity=w, permutations=99, rng=np.random.default_rng(7)
        ).fit([self.y1, self.y2])
        b = Geary_Local_MV(connectivity=w, permutations=99, rng=7).fit(
            [self.y1, self.y2]
        )
        np.testing.assert_array_equal(a.Gs, b.Gs)

    @parametrize_w
    def test_rng_ignores_global_state(self, w):
        np.random.seed(0)
        a = Geary_Local_MV(connectivity=w, permutations=99, rng=7).fit(
            [self.y1, self.y2]
        )
        np.random.seed(1)
        b = Geary_Local_MV(connectivity=w, permutations=99, rng=7).fit(
            [self.y1, self.y2]
        )
        np.testing.assert_array_equal(a.Gs, b.Gs)

    def test_rng_in_get_params(self):
        est = Geary_Local_MV(rng=3)
        assert est.get_params()["rng"] == 3
