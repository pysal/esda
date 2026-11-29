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
        np.random.seed(100)
        f = libpysal.io.open(libpysal.examples.get_path("stl_hom.txt"))
        self.y1 = np.array(f.by_col["HR8893"])
        self.y2 = np.array(f.by_col["HC8488"])

    @parametrize_w
    def test_defaults(self, w):
        lG_mv = Geary_Local_MV(connectivity=w).fit([self.y1, self.y2])
        print(lG_mv.p_sim[0])
        np.testing.assert_allclose(lG_mv.localG[0], 0.4096931479581422)
        np.testing.assert_allclose(lG_mv.p_sim[0], 0.211)

    def test_w_matches_graph_string_ids(self):
        # stl.gal ids are strings ('1'..'78') whose text order differs
        # from id_order; see gh-536
        w = libpysal.io.open(libpysal.examples.get_path("stl.gal")).read()
        g = libpysal.graph.Graph.from_W(w)
        lg_w = Geary_Local_MV(connectivity=w, permutations=0).fit([self.y1, self.y2])
        lg_g = Geary_Local_MV(connectivity=g, permutations=0).fit([self.y1, self.y2])
        np.testing.assert_allclose(lg_w.localG, lg_g.localG)
        # unit '2' (index 1), computed by hand
        np.testing.assert_allclose(lg_w.localG[1], 0.039386063748082796)

    def test_w_matches_graph_shuffled_int_ids(self):
        stl = libpysal.io.open(libpysal.examples.get_path("stl.gal")).read()
        ido = stl.id_order
        perm = np.random.default_rng(0).permutation(len(ido))
        w = libpysal.weights.W(
            {int(k): [int(j) for j in v] for k, v in stl.neighbors.items()},
            id_order=[int(ido[i]) for i in perm],
        )
        g = libpysal.graph.Graph.from_W(w)
        y = [self.y1[perm], self.y2[perm]]
        lg_w = Geary_Local_MV(connectivity=w, permutations=0).fit(y)
        lg_g = Geary_Local_MV(connectivity=g, permutations=0).fit(y)
        np.testing.assert_allclose(lg_w.localG, lg_g.localG)

    @pytest.mark.parametrize("drop_islands", [True, False])
    def test_w_islands(self, drop_islands):
        w = libpysal.weights.W(
            {0: [1], 1: [0, 2], 2: [1], 3: []}, silence_warnings=True
        )
        g = libpysal.graph.Graph.from_W(w)
        y = [np.array([1.0, 2, 4, 3]), np.array([2.0, 1, 3, 5])]
        lg_w = Geary_Local_MV(
            connectivity=w, drop_islands=drop_islands, permutations=99
        ).fit(y)
        lg_g = Geary_Local_MV(
            connectivity=g, drop_islands=drop_islands, permutations=99
        ).fit(y)
        np.testing.assert_allclose(lg_w.localG, lg_g.localG)
        np.testing.assert_allclose(lg_w.localG[3], 0.0)
        assert lg_w.p_sim.shape == (4,)
