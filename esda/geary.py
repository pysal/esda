"""
Geary's C statistic for spatial autocorrelation
"""

__author__ = "Serge Rey <sjsrey@gmail.com> "


import numpy as np
import scipy.stats as stats
from libpysal import graph, weights

from .significance import _resolve_alternative, calculate_significance

__all__ = ["Geary"]


class Geary:
    """
    Global Geary C Autocorrelation statistic

    Parameters
    ----------
    y              : array
                     (n, 1) attribute vector
    w              : W | Graph
                     spatial weights instance as W or Graph aligned with y
    transformation : {'R', 'B', 'D', 'U', 'V'}
                     weights transformation, default is row-standardized.
                     Other options include "B": binary, "D":
                     doubly-standardized, "U": untransformed (general
                     weights), "V": variance-stabilizing.
    permutations   : int
                     number of random permutations for calculation of
                     pseudo-p_values
    alternative    : None | str
                     The alternative hypothesis for the permutation p-value
                     ``p_sim``. ``None`` emits a ``DeprecationWarning`` and
                     uses ``'directed'``. See
                     ``esda.significance.calculate_significance()`` for the
                     options.
    rng            : {None, int, numpy.random.Generator}, optional
                     seed or random number generator used to draw the
                     permutations, passed to :func:`numpy.random.default_rng`.
                     If None (default), fresh entropy is drawn from the OS.

    Attributes
    ----------
    y              : array
                     original variable
    w              : W | Graph
                     spatial weights
    permutations   : int
                     number of permutations
    C              : float
                     value of statistic
    EC             : float
                     expected value
    VC             : float
                     variance of G under normality assumption
    z_norm         : float
                     z-statistic for C under normality assumption
    z_rand         : float
                     z-statistic for C under randomization assumption
    p_norm         : float
                     p-value under normality assumption (one-tailed)
    p_rand         : float
                     p-value under randomization assumption (one-tailed)
    sim            : array
                     (if permutations!=0)
                     vector of I values for permutated samples
    p_sim          : float
                     (if permutations!=0)
                     p-value based on permutations (one-tailed)
                     null: sptial randomness
                     alternative: the observed C is extreme
                     it is either extremely high or extremely low
    EC_sim         : float
                     (if permutations!=0)
                     average value of C from permutations
    VC_sim         : float
                     (if permutations!=0)
                     variance of C from permutations
    seC_sim        : float
                     (if permutations!=0)
                     standard deviation of C under permutations.
    z_sim          : float
                     (if permutations!=0)
                     standardized C based on permutations
    p_z_sim        : float
                     (if permutations!=0)
                     p-value based on standard normal approximation from
                     permutations (one-tailed)

    Examples
    --------
    >>> import libpysal
    >>> import numpy
    >>> from esda import Geary
    >>> w = libpysal.io.open(libpysal.examples.get_path("book.gal")).read()
    >>> f = libpysal.io.open(libpysal.examples.get_path("book.txt"))
    >>> y = numpy.array(f.by_col['y'])
    >>> c = Geary(y, w, permutations=0)
    >>> round(c.C, 7)
    np.float64(0.3330108)
    >>> round(c.p_norm, 7)
    np.float64(9.2e-05)

    Notes
    -----
    Technical details and derivations can be found in :cite:`cliff81`.

    """

    def __init__(
        self,
        y,
        w,
        transformation="r",
        permutations=999,
        alternative=None,
        rng=None,
    ):
        if not isinstance(w, weights.W | graph.Graph):
            raise TypeError(
                "w must be a libpysal.weights.W or libpysal.graph.Graph object, "
                f"got {type(w)} instead."
            )
        y = np.asarray(y).flatten()
        self.n = len(y)
        self.y = y
        if isinstance(w, weights.W):
            w.transform = transformation
        else:
            w = w.transform(transformation)
            self.summary = w.summary()
        self.w = w
        self._focal_ix, self._neighbor_ix = w.sparse.nonzero()
        self._weights = w.sparse.data
        self.permutations = permutations
        self.__moments()
        xn = range(len(y))
        self.xn = xn
        self.y2 = y * y
        yd = y - y.mean()
        yss = sum(yd * yd)
        s0 = self.w.s0 if isinstance(self.w, weights.W) else self.summary.s0

        self.den = yss * s0 * 2.0
        self.C = self.__calc(y)
        de = self.C - 1.0
        self.EC = 1.0
        self.z_norm = de / self.seC_norm
        self.z_rand = de / self.seC_rand
        if de > 0:
            self.p_norm = stats.norm.sf(self.z_norm)
            self.p_rand = stats.norm.sf(self.z_rand)
        else:
            self.p_norm = stats.norm.cdf(self.z_norm)
            self.p_rand = stats.norm.cdf(self.z_rand)

        if permutations:
            rng = np.random.default_rng(rng)
            sim = [self.__calc(rng.permutation(self.y)) for i in range(permutations)]
            self.sim = sim = np.array(sim)
            self.p_sim = calculate_significance(
                self.C, sim, alternative=_resolve_alternative(alternative)
            )
            self.EC_sim = sum(sim) / permutations
            self.seC_sim = np.array(sim).std()
            self.VC_sim = self.seC_sim**2
            self.z_sim = (self.C - self.EC_sim) / self.seC_sim
            self.p_z_sim = stats.norm.sf(np.abs(self.z_sim))

    @property
    def _statistic(self):
        """a standardized accessor for esda statistics"""
        return self.C

    def __moments(self):
        y = self.y
        n = self.n
        s0 = self.w.s0 if isinstance(self.w, weights.W) else self.summary.s0
        s1 = self.w.s1 if isinstance(self.w, weights.W) else self.summary.s1
        s2 = self.w.s2 if isinstance(self.w, weights.W) else self.summary.s2
        s02 = s0 * s0
        yd = y - y.mean()
        yd4 = yd**4
        yd2 = yd**2
        n2 = n * n
        k = (yd4.sum() / n) / ((yd2.sum() / n) ** 2)
        A = (n - 1) * s1 * (n2 - 3 * n + 3 - (n - 1) * k)
        B = (1.0 / 4) * ((n - 1) * s2 * (n2 + 3 * n - 6 - (n2 - n + 2) * k))
        C = s02 * (n2 - 3 - (n - 1) ** 2 * k)
        vc_rand = (A - B + C) / (n * (n - 2) * (n - 3) * s02)
        vc_norm = (1 / (2 * (n + 1) * s02)) * ((2 * s1 + s2) * (n - 1) - 4 * s02)

        self.VC_rand = vc_rand
        self.VC_norm = vc_norm
        self.seC_rand = vc_rand ** (0.5)
        self.seC_norm = vc_norm ** (0.5)

    def __calc(self, y):
        num = (self._weights * ((y[self._focal_ix] - y[self._neighbor_ix]) ** 2)).sum()
        a = (self.n - 1) * num
        return a / self.den
