import libpysal
import numpy as np
import pytest
from libpysal.common import ATOL, RTOL

from ..moran import Moran
from ..smaup import Smaup


class TestSmaup:
    def setup_method(self):
        self.w = libpysal.io.open(libpysal.examples.get_path("stl.gal")).read()
        f = libpysal.io.open(libpysal.examples.get_path("stl_hom.txt"))
        self.y = np.array(f.by_col["HR8893"])
        self.rho = Moran(self.y, self.w).I
        self.n = len(self.y)
        self.k = int(self.n / 2)

    def test_defaults(self):
        sm = Smaup(self.n, self.k, self.rho)
        assert sm.n == 78
        assert sm.k == 39
        assert pytest.approx(sm.rho) == 0.24365582621771695
        np.testing.assert_allclose(sm.smaup, 0.15221341690376405, rtol=RTOL, atol=ATOL)
        assert pytest.approx(sm.critical_01) == 0.38970613333333337
        assert pytest.approx(sm.critical_05) == 0.3557221333333333
        assert pytest.approx(sm.critical_1) == 0.3157950666666666
        assert sm.summary == "Pseudo p-value > 0.10 (H0 is not rejected)"

    @pytest.mark.parametrize(
        "rho,expected",
        [
            (-0.8, 0.08023),
            (-0.6, 0.12492),
            (-0.4, 0.13796),
            (-0.15, 0.16932),
            (0.15, 0.21088),
            (0.4, 0.23497),
            (0.6, 0.37226),
            (0.8, 0.22532),
            (1.0, 0.22532),
            (1.2, 0.22532),
        ],
    )
    def test_rho_on_boundary(self, rho, expected):
        # n=100 is a column of the critical-value tables, so the result
        # is the table entry for the row the boundary belongs to. Exact
        # boundaries use the row with the larger absolute rho, and
        # rho >= 1 uses the last row instead of falling through.
        sm = Smaup(n=100, k=50, rho=rho)
        assert sm.critical_05 == pytest.approx(expected)

    def test_sids(self):
        w = libpysal.io.open(libpysal.examples.get_path("sids2.gal")).read()
        f = libpysal.io.open(libpysal.examples.get_path("sids2.dbf"))
        SIDR = np.array(f.by_col("SIDR74"))
        rho = Moran(SIDR, w, two_tailed=False).I
        n = len(SIDR)
        k = int(n / 2)
        sm = Smaup(n, k, rho)
        np.testing.assert_allclose(sm.smaup, 0.15176796553181948, rtol=RTOL, atol=ATOL)
        assert pytest.approx(sm.critical_01) == 0.23404000000000003
        assert pytest.approx(sm.critical_05) == 0.21088
        assert pytest.approx(sm.critical_1) == 0.18239
        assert sm.summary == "Pseudo p-value > 0.10 (H0 is not rejected)"
