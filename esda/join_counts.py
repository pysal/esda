"""
Spatial autocorrelation for binary attributes

"""

__author__ = "Sergio J. Rey <srey@asu.edu> , Luc Anselin <luc.anselin@asu.edu>"


import warnings

import numpy as np
import pandas as pd
from libpysal.weights import W
from scipy.stats import chi2, chi2_contingency, norm

from .crand import njit as _njit
from .significance import calculate_significance

__all__ = ["Join_Counts"]

PERMUTATIONS = 999


def _warn_drop_islands(drop_islands):
    """Warn that ``drop_islands`` is deprecated (GH531)."""
    if drop_islands is not None:
        warnings.warn(
            "The `drop_islands` keyword is deprecated, has no effect and will be "
            "removed in a future release of esda. Islands never contribute joins.",
            FutureWarning,
            stacklevel=3,
        )


def _warn_deprecated(name, alternative):
    """Warn that a Join_Counts attribute is deprecated (GH506)."""
    warnings.warn(
        f"`Join_Counts.{name}` is deprecated and will be removed in a future "
        f"release of esda. {alternative}",
        FutureWarning,
        stacklevel=3,
    )


def _falling(x, k):
    """Falling factorial x^(k) = x (x-1) ... (x-k+1)."""
    out = 1.0
    for i in range(k):
        out *= x - i
    return out


def _nonfree_moments(sparse, n1, n):
    """Mean and variance of BB and BW under nonfree sampling.

    Cliff and Ord (1981), equations 1.40-1.41 and 1.48-1.49, i.e. the
    moments under random permutation of the observed values (as in spdep's
    ``joincount.test``). ``BW`` is the total count of black-white joins.
    """
    a = sparse.tocsr().astype(float)
    a.eliminate_zeros()
    a.data[:] = 1.0  # binary
    s0 = a.sum()
    s1 = 0.5 * ((a + a.T).power(2)).sum()
    s2 = (
        (np.asarray(a.sum(axis=1)).ravel() + np.asarray(a.sum(axis=0)).ravel()) ** 2
    ).sum()
    n2 = n - n1
    n_2, n_3, n_4 = _falling(n, 2), _falling(n, 3), _falling(n, 4)

    ebb = 0.5 * s0 * _falling(n1, 2) / n_2
    vbb = (
        0.25
        * (
            s1 * _falling(n1, 2) / n_2
            + (s2 - 2 * s1) * _falling(n1, 3) / n_3
            + (s0**2 + s1 - s2) * _falling(n1, 4) / n_4
        )
        - ebb**2
    )
    ebw = s0 * n1 * n2 / n_2
    vbw = (
        0.25
        * (
            2 * s1 * n1 * n2 / n_2
            + (s2 - 2 * s1) * n1 * n2 * (n1 + n2 - 2) / n_3
            + 4 * (s0**2 + s1 - s2) * _falling(n1, 2) * _falling(n2, 2) / n_4
        )
        - ebw**2
    )
    return ebb, vbb, ebw, vbw


class Join_Counts:
    """Binary Join Counts


    Parameters
    ----------

    y               : array
                      binary variable measured across n spatial units
    w               : W | Graph
                      spatial weights instance as W or Graph aligned with y
    permutations    : int
                      number of random permutations for calculation of pseudo-p_values

    Attributes
    ----------
    y            : array
                   original variable
    w            : W
                   original w object
    permutations : int
                   number of permutations
    bb           : float
                   number of black-black joins
    ww           : float
                   number of white-white joins
    bw           : float
                   number of black-white joins
    J            : float
                   number of joins
    sim_bb       : array
                   (if permutations>0)
                   vector of bb values for permuted samples
    p_sim_bb     : array
                  (if permutations>0)
                   p-value based on permutations (one-sided)
                   null: spatial randomness
                   alternative: the observed bb is greater than under randomness
    mean_bb      : float
                   average of permuted bb values
    min_bb       : float
                   minimum of permuted bb values
    max_bb       : float
                   maximum of permuted bb values
    sim_bw       : array
                   (if permutations>0)
                   vector of bw values for permuted samples
    p_sim_bw     : array
                   (if permutations>0)
                   p-value based on permutations (one-sided)
                   null: spatial randomness
                   alternative: the observed bw is greater than under randomness
    mean_bw      : float
                   average of permuted bw values
    min_bw       : float
                   minimum of permuted bw values
    max_bw       : float
                   maximum of permuted bw values
    ebb          : float
                   expected bb under nonfree sampling (random permutation)
    vbb          : float
                   variance of bb under nonfree sampling
    z_bb         : float
                   z-value of bb under the normal approximation
    p_z_bb       : float
                   analytical p-value for bb (one-sided)
                   alternative: the observed bb is greater than under randomness
    ebw          : float
                   expected bw under nonfree sampling (random permutation)
    vbw          : float
                   variance of bw under nonfree sampling
    z_bw         : float
                   z-value of bw under the normal approximation
    p_z_bw       : float
                   analytical p-value for bw (one-sided)
                   alternative: the observed bw is greater than under randomness
    chi2         : float
                   Pearson chi-square statistic (no continuity correction)
                   on the contingency table of join counts. Only use it
                   with ``p_sim_chi2``: joins are not independent, so the
                   standard chi-square distribution is not a valid reference.
    chi2_p       : float
                   Deprecated (GH506). Chi-square(1) p-value for chi2, which
                   wrongly assumes independent joins. Use ``p_z_bb``,
                   ``p_z_bw`` or ``p_sim_chi2``.
    chi2_dof     : int
                   Deprecated (GH506). Degrees of freedom for ``chi2_p``.
    crosstab     : DataFrame
                   Contingency table for observed join counts
    expected     : DataFrame
                   Expected contingency table for the null
    p_sim_chi2   : float
                   p-value for chi2 under random spatial permutations
    sim_autocorr_chi2 : float
                   Deprecated (GH506); ill-defined. Use ``p_sim_autocorr_pos``,
                   ``p_sim_autocorr_neg`` or ``p_sim_chi2``.
    drop_islands : None
        Deprecated and ignored; will be removed in a future release.
        Islands never contribute joins, so the statistic is the same
        whether or not they are kept in the adjacency list. Passing
        any value other than ``None`` emits a ``FutureWarning``.

    Examples
    --------
    >>> import numpy as np
    >>> import libpysal
    >>> w = libpysal.weights.lat2W(4, 4)
    >>> y = np.ones(16)
    >>> y[0:8] = 0
    >>> np.random.seed(12345)
    >>> from esda import Join_Counts
    >>> jc = Join_Counts(y, w)
    >>> jc.bb
    np.float64(10.0)
    >>> jc.bw
    np.float64(4.0)
    >>> jc.ww
    np.float64(10.0)
    >>> jc.J
    np.float64(24.0)
    >>> len(jc.sim_bb)
    999
    >>> round(jc.p_sim_bb, 3)
    np.float64(0.003)
    >>> round(np.mean(jc.sim_bb), 3)
    np.float64(5.547)
    >>> np.max(jc.sim_bb)
    np.float64(10.0)
    >>> np.min(jc.sim_bb)
    np.float64(0.0)
    >>> len(jc.sim_bw)
    999
    >>> jc.p_sim_bw
    np.float64(1.0)
    >>> np.mean(jc.sim_bw)
    np.float64(12.811811811811811)
    >>> np.max(jc.sim_bw)
    np.float64(24.0)
    >>> np.min(jc.sim_bw)
    np.float64(7.0)
    >>> round(jc.ebb, 3)
    np.float64(5.6)
    >>> round(jc.z_bb, 3)
    np.float64(3.217)
    >>> round(jc.p_z_bb, 4)
    np.float64(0.0006)
    >>> jc.p_sim_chi2
    np.float64(0.008)

    Notes
    -----
    Technical details and derivations can be found in :cite:`cliff81`.

    The analytical tests (``z_bb``, ``z_bw``) use the normal approximation
    with moments under nonfree sampling, i.e. random permutation of the
    observed values, as in spdep's ``joincount.test``. Asymptotic normality
    requires :math:`S_0^{-2} \\mathrm{var}(T)` to be of order :math:`n^{-1}`.
    It can fail on graphs dominated by a few highly connected units (e.g. a
    star). In those cases, prefer the permutation p-values (``p_sim_bb``,
    ``p_sim_bw``).

    """

    def __init__(self, y, w, permutations=PERMUTATIONS, drop_islands=None):
        _warn_drop_islands(drop_islands)
        y = np.asarray(y).flatten()

        if isinstance(w, W):
            w.transform = "b"  # ensure we have binary weights
            self.w = w
            self.adj_list = self.w.to_adjlist(remove_symmetric=False, drop_islands=True)
        else:
            w = w.transform("b")
            self.w = w
            self.adj_list = w.adjacency.drop(w.isolates).reset_index()
        self.y = y
        self.permutations = permutations
        s0 = w.s0 if isinstance(w, W) else w._adjacency.sum()
        self.J = s0 / 2.0
        results = self.__calc(self.y)
        self.bb = results[0]
        self.ww = results[1]
        self.bw = results[2]
        self.chi2 = results[3]
        self._chi2_p = results[4]
        self._chi2_dof = results[5]
        self.autocorr_pos = self.bb + self.ww
        self.autocorr_neg = self.bw

        n1 = int((self.y == 1).sum())
        self.ebb, self.vbb, self.ebw, self.vbw = _nonfree_moments(
            w.sparse, n1, len(self.y)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            self.z_bb = (self.bb - self.ebb) / np.sqrt(self.vbb)
            self.z_bw = (self.bw - self.ebw) / np.sqrt(self.vbw)
        self.p_z_bb = norm.sf(self.z_bb)
        self.p_z_bw = norm.sf(self.z_bw)

        crosstab = pd.DataFrame(data=results[-1])
        id_names = ["W", "B"]
        idx = pd.Index(id_names, name="Focal")
        crosstab.set_index(idx, inplace=True)
        crosstab.columns = pd.Index(id_names, name="Neighbor")
        self.crosstab = crosstab
        expected = pd.DataFrame(data=results[6])
        expected.set_index(idx, inplace=True)
        expected.columns = pd.Index(id_names, name="Neighbor")
        self.expected = expected
        self.calc = self.__calc

        if permutations:
            sim = []
            i = 0
            while i < permutations:
                try:
                    res = self.__calc(np.random.permutation(self.y))
                    sim.append(res)
                    i += 1
                except ValueError:
                    # expected count of 0 -> inadmissible
                    pass
            sim_jc = np.array(sim, dtype=object)
            self.sim_bb = sim_jc[:, 0]
            self.min_bb = np.min(self.sim_bb)
            self.mean_bb = np.mean(self.sim_bb)
            self.max_bb = np.max(self.sim_bb)
            self.sim_bw = sim_jc[:, 2]
            self.min_bw = np.min(self.sim_bw)
            self.mean_bw = np.mean(self.sim_bw)
            self.max_bw = np.max(self.sim_bw)
            self.sim_autocurr_pos = sim_jc[:, 0] + sim_jc[:, 1]
            self.sim_autocurr_neg = sim_jc[:, 2]
            self.sim_chi2 = sim_jc[:, 3]

            stat = (self.autocorr_pos - np.mean(self.sim_autocurr_pos)) ** 2 / np.mean(
                self.sim_autocurr_pos
            ) ** 2 + (
                self.autocorr_neg - np.mean(self.sim_autocurr_neg)
            ) ** 2 / np.mean(self.sim_autocurr_pos) ** 2
            self._sim_autocorr_chi2 = 1 - chi2.cdf(stat, 1)

            p_sim_bb = self.__pseudop(self.sim_bb, self.bb)
            p_sim_bw = self.__pseudop(self.sim_bw, self.bw)
            p_sim_chi2 = self.__pseudop(self.sim_chi2, self.chi2)
            p_sim_autocorr_pos = self.__pseudop(
                self.sim_autocurr_pos, self.autocorr_pos
            )
            p_sim_autocorr_neg = self.__pseudop(
                self.sim_autocurr_neg, self.autocorr_neg
            )
            self.p_sim_bb = p_sim_bb
            self.p_sim_bw = p_sim_bw
            self.p_sim_chi2 = p_sim_chi2
            self.p_sim_autocorr_pos = p_sim_autocorr_pos
            self.p_sim_autocorr_neg = p_sim_autocorr_neg

    def __calc(self, z):
        adj_list = self.adj_list
        zseries = pd.Series(
            z,
            index=self.w.id_order if hasattr(self.w, "id_order") else self.w.unique_ids,
        )
        # Zero-weight links (e.g. islands as self-neighbors) are not joins
        adj_list = adj_list[adj_list.weight != 0]
        focal = zseries.loc[adj_list.focal].values
        neighbor = zseries.loc[adj_list.neighbor].values
        sim = focal == neighbor
        dif = 1 - sim
        bb = (focal * sim).sum() / 2
        ww = ((1 - focal) * sim).sum() / 2
        bw = (focal * dif).sum() / 2
        wb = ((1 - focal) * dif).sum() / 2
        table = [[ww, wb], [bw, bb]]
        chi2 = chi2_contingency(table, correction=False)
        stat, pvalue, dof, expected = chi2
        return (bb, ww, bw + wb, stat, pvalue, dof, expected, np.array(table))

    def __pseudop(self, sim, jc):
        # The simulated join counts are an object array, which numba rejects.
        return calculate_significance(
            float(jc), sim.astype(float), alternative="greater"
        )

    @property
    def chi2_p(self):
        """Deprecated: chi-square(1) p-value assuming independent joins."""
        _warn_deprecated(
            "chi2_p",
            "Joins are not independent, so a chi-square reference distribution "
            "is invalid (GH506). Use `p_z_bb`/`p_z_bw` or `p_sim_chi2` instead.",
        )
        return self._chi2_p

    @property
    def chi2_dof(self):
        """Deprecated: degrees of freedom for the deprecated ``chi2_p``."""
        _warn_deprecated(
            "chi2_dof",
            "It only applies to the deprecated `chi2_p` (GH506).",
        )
        return self._chi2_dof

    @property
    def sim_autocorr_chi2(self):
        """Deprecated: ill-defined p-value for autocorrelation joins."""
        _warn_deprecated(
            "sim_autocorr_chi2",
            "Use `p_sim_autocorr_pos`/`p_sim_autocorr_neg` or `p_sim_chi2` instead.",
        )
        return self._sim_autocorr_chi2

    @property
    def _statistic(self):
        return self.bw


# --------------------------------------------------------------
# Conditional Randomization Function Implementations
# --------------------------------------------------------------
@_njit(fastmath=True)
def _local_join_count_crand():
    raise NotImplementedError
