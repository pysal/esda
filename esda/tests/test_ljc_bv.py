# based off: https://github.com/pysal/esda/blob/master/tests/test_join_counts.py
import numpy as np
import pytest
from libpysal import graph
from libpysal.weights import KNN
from libpysal.weights.util import lat2W

from esda.join_counts_local_bv import Join_Counts_Local_BV

parametrize_w = pytest.mark.parametrize(
    "w",
    [
        lat2W(4, 4),
        graph.Graph.from_W(lat2W(4, 4)),
    ],
    ids=["W", "Graph"],
)


class TestLocalJoinCountsBV:
    """Unit test for Local Join Counts (bivariate)"""

    def setup_method(self):
        self.x = np.ones(16)
        self.x[0:8] = 0
        self.z = [0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1]

    @parametrize_w
    def test_bjc(self, w):
        np.random.seed(12345)
        with pytest.WARN_ALT_HYPOTHESIS_DEPR:
            ljc_bv_case1 = Join_Counts_Local_BV(connectivity=w).fit(
                self.x, self.z, case="BJC"
            )
        assert np.array_equal(
            ljc_bv_case1.LJC, [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0]
        )

    @parametrize_w
    def test_clc(self, w):
        np.random.seed(12345)
        with pytest.WARN_ALT_HYPOTHESIS_DEPR:
            ljc_bv_case2 = Join_Counts_Local_BV(connectivity=w).fit(
                self.x, self.z, case="CLC"
            )
        assert np.array_equal(
            ljc_bv_case2.LJC, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 2, 2]
        )

    @pytest.mark.parametrize(
        "w",
        [
            KNN.from_array(np.array([(i, j) for i in range(4) for j in range(4)]), k=3),
            graph.Graph.build_knn(
                np.array([(i, j) for i in range(4) for j in range(4)]), k=3
            ),
        ],
        ids=["W", "Graph"],
    )
    @pytest.mark.parametrize("case", ["BJC", "CLC"])
    def test_asymmetric_weights_raises(self, w, case):
        with pytest.raises(ValueError, match="not defined for asymmetric weights"):
            Join_Counts_Local_BV(connectivity=w).fit(
                self.x, self.z, case=case, permutations=0
            )
