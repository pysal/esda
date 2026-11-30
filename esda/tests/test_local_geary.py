import libpysal
import numpy as np
import pytest

from esda.geary_local import Geary_Local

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


class TestGearyLocal:
    def setup_method(self):
        np.random.seed(10)
        f = libpysal.io.open(libpysal.examples.get_path("stl_hom.txt"))
        self.y = np.array(f.by_col["HR8893"])

    @parametrize_w
    def test_defaults(self, w):
        with pytest.WARN_ALT_HYPOTHESIS_DEPR:
            lG = Geary_Local(connectivity=w).fit(self.y)
        np.testing.assert_allclose(lG.localG[0], 0.696703432)
        np.testing.assert_allclose(lG.p_sim[0], 0.19)


class TestGearyLocalAlignment:
    """gh-536: groupby sorts by id label, so per-observation results were
    attached to the wrong units whenever id_order is not sorted; islands
    additionally crashed on the W path under the default
    drop_islands=True."""

    def setup_method(self):
        np.random.seed(10)
        f = libpysal.io.open(libpysal.examples.get_path("stl_hom.txt"))
        self.y = np.array(f.by_col["HR8893"], dtype=float)

    def test_w_matches_graph_string_ids(self):
        w = libpysal.io.open(libpysal.examples.get_path("stl.gal")).read()
        g = libpysal.graph.Graph.from_W(w)
        r_w = Geary_Local(connectivity=w, permutations=0).fit(self.y)
        r_g = Geary_Local(connectivity=g, permutations=0).fit(self.y)
        np.testing.assert_allclose(r_w.localG, r_g.localG)
        # hand-computed value for focal "2" (position 1 in id_order)
        z = (self.y - self.y.mean()) / self.y.std()
        S = sum(w.weights["2"])
        expected = sum(
            (wj / S) * (z[w.id_order.index("2")] - z[w.id_order.index(j)]) ** 2
            for j, wj in zip(w.neighbors["2"], w.weights["2"], strict=False)
        )
        np.testing.assert_allclose(r_w.localG[1], expected)
        np.testing.assert_allclose(r_g.localG[1], expected)

    def test_w_matches_graph_shuffled_int_ids(self):
        w_src = libpysal.io.open(libpysal.examples.get_path("stl.gal")).read()
        rng = np.random.default_rng(7)
        perm = rng.permutation(len(w_src.id_order))
        id_map = {str(k): str(i) for i, k in enumerate(w_src.id_order)}
        neighbors = {
            id_map[k]: [id_map[j] for j in v] for k, v in w_src.neighbors.items()
        }
        weights = {id_map[k]: list(v) for k, v in w_src.weights.items()}
        id_order = [id_map[w_src.id_order[p]] for p in perm]
        w = libpysal.weights.W(
            neighbors, weights, id_order=id_order, silence_warnings=True
        )
        g = libpysal.graph.Graph.from_W(w)
        y = self.y[perm]
        r_w = Geary_Local(connectivity=w, permutations=0).fit(y)
        r_g = Geary_Local(connectivity=g, permutations=0).fit(y)
        np.testing.assert_allclose(r_w.localG, r_g.localG)
        # hand reference: row-standardized neighbor sum of squared z-gaps
        z = (y - y.mean()) / y.std()
        expected = np.zeros(len(y))
        for pos, focal in enumerate(id_order):
            S = sum(weights[focal])
            if S == 0:
                continue
            expected[pos] = sum(
                (wj / S) * (z[pos] - z[id_order.index(j)]) ** 2
                for j, wj in zip(neighbors[focal], weights[focal], strict=False)
            )
        np.testing.assert_allclose(r_w.localG, expected)
        np.testing.assert_allclose(r_g.localG, expected)

    @pytest.mark.parametrize("drop_islands", [True, False])
    def test_w_islands(self, drop_islands):
        neighbors = {"0": ["1"], "1": ["0", "2"], "2": ["1"], "3": []}
        weights = {k: [1.0] * len(v) for k, v in neighbors.items()}
        w = libpysal.weights.W(
            neighbors,
            weights,
            id_order=["2", "0", "3", "1"],
            silence_warnings=True,
        )
        g = libpysal.graph.Graph.from_W(w)
        y = np.array([1.0, 2.0, 9.0, 4.0])
        with pytest.WARN_ALT_HYPOTHESIS_DEPR:
            r_w = Geary_Local(
                connectivity=w,
                permutations=99,
                drop_islands=drop_islands,
                seed=42,
            ).fit(y)
        with pytest.WARN_ALT_HYPOTHESIS_DEPR:
            r_g = Geary_Local(
                connectivity=g,
                permutations=99,
                drop_islands=drop_islands,
                seed=42,
            ).fit(y)
        np.testing.assert_allclose(r_w.localG, r_g.localG)
        assert r_w.localG.shape == (4,)
        assert r_g.localG.shape == (4,)
        # island "3" sits at position 2 in id_order: empty sum -> 0
        np.testing.assert_allclose(r_w.localG[2], 0.0)
        np.testing.assert_allclose(r_g.localG[2], 0.0)
        assert r_w.p_sim.shape == (4,)
        assert r_g.p_sim.shape == (4,)
