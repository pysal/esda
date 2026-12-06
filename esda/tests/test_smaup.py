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
