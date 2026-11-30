"""Geary Unittest."""

import numpy as np
import pytest
from libpysal import examples, graph
from libpysal.io import open as popen
from libpysal.weights import Rook

from .. import geary

w = Rook.from_shapefile(examples.get_path("columbus.shp"))
w.transform = "r"

parametrize_w = pytest.mark.parametrize(
    "w",
    [
        w,
        graph.Graph.from_W(w),
    ],
    ids=["W", "Graph"],
)


class TestGeary:
    """Geary class for unit tests."""

    def setup_method(self):
        f = popen(examples.get_path("columbus.dbf"))
        self.y = np.array(f.by_col["CRIME"])

    @parametrize_w
    def test_default(self, w):
        c = geary.Geary(self.y, w, permutations=0)
        np.testing.assert_allclose(c.C, 0.5154408058652411)
        np.testing.assert_allclose(c.EC, 1.0)
        np.testing.assert_allclose(c.VC_norm, 0.011403109626468939)
        np.testing.assert_allclose(c.seC_norm, 0.10678534368755357)
        np.testing.assert_allclose(c.p_norm, 2.8436375936967054e-06)
        np.testing.assert_allclose(c.z_norm, -4.5376938201608)

        np.testing.assert_allclose(c.VC_rand, 0.010848882767131886)
        np.testing.assert_allclose(c.p_rand, 1.6424069196305004e-06)
        np.testing.assert_allclose(c.z_rand, -4.652156651668989)

        c = geary.Geary(self.y, w, permutations=999, rng=12345)
        np.testing.assert_allclose(c.C, 0.5154408058652411)
        np.testing.assert_allclose(c.EC, 1.0)
        np.testing.assert_allclose(c.VC_norm, 0.011403109626468939)
        np.testing.assert_allclose(c.seC_norm, 0.10678534368755357)
        np.testing.assert_allclose(c.p_norm, 2.8436375936967054e-06)
        np.testing.assert_allclose(c.z_norm, -4.5376938201608)

        np.testing.assert_allclose(c.VC_rand, 0.010848882767131886)
        np.testing.assert_allclose(c.p_rand, 1.6424069196305004e-06)
        np.testing.assert_allclose(c.z_rand, -4.652156651668989)

        np.testing.assert_allclose(c.EC_sim, 1.0000398744630914)
        np.testing.assert_allclose(c.VC_sim, 0.00976289417812556)
        np.testing.assert_allclose(c.p_sim, 0.001)
        np.testing.assert_allclose(c.p_z_sim, 4.6836730399490443e-07)

    @parametrize_w
    def test_rng_reproducible(self, w):
        a = geary.Geary(self.y, w, permutations=99, rng=7)
        b = geary.Geary(self.y, w, permutations=99, rng=7)
        np.testing.assert_array_equal(a.sim, b.sim)
        assert a.p_sim == b.p_sim

    @parametrize_w
    def test_rng_generator(self, w):
        a = geary.Geary(self.y, w, permutations=99, rng=np.random.default_rng(7))
        b = geary.Geary(self.y, w, permutations=99, rng=7)
        np.testing.assert_array_equal(a.sim, b.sim)

    @parametrize_w
    def test_rng_ignores_global_state(self, w):
        np.random.seed(0)
        a = geary.Geary(self.y, w, permutations=99, rng=7)
        np.random.seed(1)
        b = geary.Geary(self.y, w, permutations=99, rng=7)
        np.testing.assert_array_equal(a.sim, b.sim)
