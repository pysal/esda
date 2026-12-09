import numpy as np
import pytest
from scipy.stats import poisson

from .. import mixture_smoothing as m_s


class TestNPMixtureSmoother:
    """Mixture Smoothing Unit Tests"""

    def setup_method(self):
        self.e = np.array([10, 5, 12, 20])
        self.b = np.array([100, 150, 80, 200])

    def test_defaults(self):
        """Test the main class"""
        mix = m_s.NP_Mixture_Smoother(self.e, self.b)

        np.testing.assert_array_almost_equal(
            mix.r, np.array([0.10981748, 0.03445252, 0.11017833, 0.11018034])
        )
        np.testing.assert_array_almost_equal(mix.category, np.array([1, 0, 1, 1]))

        left, right = mix.getSeed()
        np.testing.assert_array_almost_equal(left, np.array([0.5, 0.5]))
        np.testing.assert_array_almost_equal(right, np.array([0.03333333, 0.15]))

        left, right = mix.getRateEstimates()
        np.testing.assert_allclose(left, mix.r)
        np.testing.assert_array_equal(right, mix.category)

        d = mix.mixalg()
        rate = self.e.sum() / self.b.sum()
        np.testing.assert_allclose(d["mix_den"], poisson.pmf(self.e, self.b * rate))
        np.testing.assert_array_almost_equal(d["gradient"], np.array([1.0]))
        np.testing.assert_array_almost_equal(d["p"], np.array([1.0]))
        np.testing.assert_allclose(d["grid"], [rate])

        assert d["k"] == 1
        assert d["accuracy"] == pytest.approx(0.0)

    @pytest.mark.parametrize(
        ("last_rate", "rates", "weights"),
        [
            (0.11, [0.01, 0.10], [0.25, 0.75]),
            (0.20, [0.01, 0.10, 0.20], [0.25, 0.45, 0.30]),
        ],
    )
    def test_combine(self, last_rate, rates, weights):
        mix = m_s.NP_Mixture_Smoother(self.e, self.b)
        mix.k = 5
        result = mix.combine(
            {
                "grid": np.array([0.01, 0.015, 0.10, 0.105, last_rate]),
                "p": np.array([0.10, 0.15, 0.20, 0.25, 0.30]),
            }
        )

        # One EM update from the expected groups, including the last component.
        probs = poisson.pmf(self.e[:, None], self.b[:, None] * rates) * weights
        posterior = probs / probs.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(result["p"], posterior.mean(axis=0))
        np.testing.assert_allclose(
            result["grid"], (posterior.T @ self.e) / (posterior.T @ self.b)
        )

    def test_combine_all_components(self):
        mix = m_s.NP_Mixture_Smoother(self.e, self.b, limit=1.0)
        assert mix.k == 1
        np.testing.assert_allclose(mix.r, self.e.sum() / self.b.sum())
