import numpy as np
import pandas as pd
from libpysal import weights
from sklearn.base import BaseEstimator

from esda.crand import _prepare_univariate
from esda.crand import crand as _crand_plus
from esda.crand import njit as _njit
from esda.join_counts import _check_symmetric, _warn_drop_islands

PERMUTATIONS = 999


class Join_Counts_Local(BaseEstimator):
    """Univariate Local Join Count Statistic"""

    def __init__(
        self,
        connectivity=None,
        permutations=PERMUTATIONS,
        n_jobs=1,
        keep_simulations=True,
        seed=None,
        island_weight=0,
        drop_islands=None,
        alternative=None,
    ):
        """
        Initialize a Local_Join_Count estimator

        Parameters
        ----------
        connectivity : W | Graph
            spatial weights instance as W or Graph aligned with y (must be symmetric)
        permutations : int
            number of random permutations for calculation of pseudo
            p_values
        n_jobs : int
            Number of cores to be used in the conditional randomisation. If -1,
            all available cores are used.
        keep_simulations : bool (default True)
           If True, the entire matrix of replications under the null
           is stored in memory and accessible; otherwise, replications
           are not saved
        seed : None/int
           Seed to ensure reproducibility of conditional randomizations.
           Must be set here, and not outside of the function, since numba
           does not correctly interpret external seeds
           nor numpy.random.RandomState instances.
        island_weight:
            value to use as a weight for the "fake" neighbor for every island.
            If numpy.nan, will propagate to the final local statistic depending
            on the `stat_func`. If 0, then the lag is always zero for islands.
        drop_islands : None
            Deprecated and ignored; will be removed in a future release.
            Islands never contribute joins, so the statistic is the same
            whether or not they are kept in the adjacency list. Passing
            any value other than ``None`` emits a ``FutureWarning``.
        alternative : None | str = None
            The alternative hypothesis for conditional randomization.
            See ``crand.crand()`` for complete description.

        Attributes
        ----------
        LJC             : numpy array
                          array containing the univariate
                          Local Join Count (LJC).
        p_sim           : numpy array
                          array containing the simulated
                          p-values for each unit.

        """

        self.connectivity = connectivity
        self.permutations = permutations
        self.n_jobs = n_jobs
        self.keep_simulations = keep_simulations
        self.seed = seed
        self.island_weight = island_weight
        self.drop_islands = drop_islands
        self.alternative = alternative

    def fit(self, y, n_jobs=1, permutations=999):
        """
        Parameters
        ----------
        y               : numpy.ndarray
                          array containing binary (0/1) data
        Returns
        -------
        the fitted estimator.

        Notes
        -----
        Technical details and derivations found in :cite:`AnselinLi2019`.

        Examples
        --------
        >>> import libpysal
        >>> import numpy
        >>> w = libpysal.weights.lat2W(4, 4)
        >>> y = numpy.ones(16)
        >>> y[0:8] = 0
        >>> from esda import Join_Counts_Local
        >>> LJC_uni = Join_Counts_Local(
        ...     connectivity=w, seed=12345, alternative='two-sided',
        ... ).fit(y)
        >>> LJC_uni.LJC
        array([0., 0., 0., 0., 0., 0., 0., 0., 2., 3., 3., 2., 2., 3., 3., 2.])
        >>> LJC_uni.p_sim
        array([  nan,   nan,   nan,   nan,   nan,   nan,   nan,   nan, 0.912,
               0.488, 0.488, 0.912, 0.436, 0.192, 0.192, 0.436], dtype=float32)

        Guerry data replicating GeoDa tutorial

        >>> import geopandas as gpd
        >>> guerry = libpysal.examples.load_example('Guerry')
        >>> guerry_ds = gpd.read_file(guerry.get_path('guerry.shp'))
        >>> guerry_ds['SELECTED'] = 0
        >>> guerry_ds.loc[(guerry_ds['Donatns'] > 10997), 'SELECTED'] = 1
        >>> w = libpysal.weights.Queen.from_dataframe(guerry_ds, use_index=False)
        >>> LJC_uni = Join_Counts_Local(
        ...     connectivity=w, seed=12345, alternative='two-sided',
        ... ).fit(guerry_ds['SELECTED'])
        >>> LJC_uni.LJC
        array([0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 3., 3., 0.,
               1., 0., 0., 0., 0., 0., 0., 1., 0., 1., 0., 0., 0., 0., 0., 0., 1.,
               0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
               0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
               0., 0., 0., 0., 0., 0., 3., 0., 0., 0., 0., 0., 2., 0., 3., 0., 0.])
        >>> LJC_uni.p_sim
        array([  nan,   nan,   nan,   nan,   nan,   nan,   nan,   nan,   nan,
                 nan,   nan,   nan, 0.84 ,   nan, 0.044, 0.044,   nan, 1.   ,
                 nan,   nan,   nan,   nan,   nan,   nan, 1.   ,   nan, 0.626,
                 nan,   nan,   nan,   nan,   nan,   nan, 1.   ,   nan,   nan,
                 nan,   nan,   nan,   nan,   nan,   nan,   nan,   nan,   nan,
                 nan,   nan,   nan,   nan,   nan,   nan,   nan,   nan, 1.   ,
                 nan,   nan,   nan,   nan,   nan,   nan,   nan,   nan,   nan,
                 nan,   nan,   nan,   nan,   nan,   nan,   nan,   nan,   nan,
                 nan,   nan, 0.07 ,   nan,   nan,   nan,   nan,   nan, 0.262,
                 nan, 0.112,   nan,   nan], dtype=float32)
        """
        # Need to ensure that the np.array() are of
        # dtype='float' for numba
        y = np.array(y, dtype="float")

        w = self.connectivity
        # Fill the diagonal with 0s
        if isinstance(w, weights.W):
            w = weights.util.fill_diagonal(w, val=0)
            w.transform = "b"
        else:
            w = w.assign_self_weight(0).eliminate_zeros().transform("b")
        _check_symmetric(w)

        keep_simulations = self.keep_simulations
        n_jobs = self.n_jobs
        # seed = self.seed

        self.y = y
        self.n = len(y)
        self.w = w

        _warn_drop_islands(self.drop_islands)
        self.LJC = self._statistic(y, w, True)

        if permutations:
            self.p_sim, self.rjoins = _crand_plus(
                z=self.y,
                w=self.w,
                observed=self.LJC,
                permutations=permutations,
                keep=keep_simulations,
                n_jobs=n_jobs,
                stat_func=_ljc_uni,
                seed=self.seed,
                island_weight=self.island_weight,
                alternative=self.alternative,
            )
            # Set p-values for those with LJC of 0 to NaN
            self.p_sim[self.LJC == 0] = "NaN"

        return self

    @staticmethod
    def _statistic(y, w, drop_islands):
        # Create adjacency list. Note that remove_symmetric=False - this is
        # different from the esda.Join_Counts() function.
        if isinstance(w, weights.W):
            adj_list = w.to_adjlist(remove_symmetric=False, drop_islands=drop_islands)
            ids = w.id_order
            zseries = pd.Series(y, index=ids)
        else:
            if drop_islands:
                adj_list = w.adjacency.drop(w.isolates).reset_index()
            else:
                adj_list = w.adjacency.reset_index()
            ids = w.unique_ids
            zseries = pd.Series(y, index=ids)
        focal = zseries.loc[adj_list.focal].values
        neighbor = zseries.loc[adj_list.neighbor].values
        # Zero-weight links (islands coded as self-neighbors) are not joins
        linked = adj_list.weight.values != 0
        LJC = (focal == 1) & (neighbor == 1) & linked
        adj_list_LJC = pd.DataFrame(
            adj_list.focal.values, LJC.astype("uint8")
        ).reset_index()
        adj_list_LJC.columns = ["LJC", "ID"]
        # Align to the weights id order; islands (absent when dropped) get 0
        adj_list_LJC = (
            adj_list_LJC.groupby(by="ID", sort=False).sum().reindex(ids, fill_value=0)
        )
        LJC = np.array(adj_list_LJC.LJC.values, dtype="float")
        return LJC


# --------------------------------------------------------------
# Conditional Randomization Function Implementations
# --------------------------------------------------------------

# Note: scaling not used


@_njit(fastmath=True)
def _ljc_uni(i, z, permuted_ids, weights_i, scaling):  # noqa: ARG001 - Unused function argument: `scaling`
    # self_weight = weights_i[0]
    other_weights = weights_i[1:]
    zi, zrand = _prepare_univariate(i, z, permuted_ids, other_weights)
    return zi * (zrand @ other_weights)
