import functools
import inspect
import os
import warnings

import numpy as np
from libpysal.graph import Graph

_MAX_ISOLATES_SHOWN = 5


def _warn_isolates(consequence):
    """Decorate a function to warn when its ``w`` is a Graph with isolates.

    ``Graph`` does not warn about isolates on its own, as whether they matter
    depends on the use case (see pysal/libpysal#807). ``W`` already warns on
    construction, so it is not checked again here.

    Parameters
    ----------
    consequence : str
        Sentence describing how isolates affect the decorated statistic. It is
        appended to the warning message.

    Returns
    -------
    callable
        Decorator for functions and methods with a parameter named ``w``.
    """

    def decorator(func):
        signature = inspect.signature(func)
        # Attribute the warning to the first caller outside of the module that
        # defines ``func``, so that subclasses do not hide the user's code.
        # Prefixes equal to the full filename are not matched on Python < 3.14.
        skip = tuple(
            os.path.splitext(path)[0] for path in (__file__, func.__code__.co_filename)
        )

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            w = signature.bind(*args, **kwargs).arguments["w"]
            if isinstance(w, Graph) and len(w.isolates):
                n_isolates = len(w.isolates)
                ids = ", ".join(str(i) for i in w.isolates[:_MAX_ISOLATES_SHOWN])
                if n_isolates > _MAX_ISOLATES_SHOWN:
                    ids += f" and {n_isolates - _MAX_ISOLATES_SHOWN} more"
                noun = "isolate" if n_isolates == 1 else "isolates"
                warnings.warn(
                    f"The graph contains {n_isolates} {noun} (observations with "
                    f"no neighbors): {ids}. {consequence}",
                    UserWarning,
                    skip_file_prefixes=skip,
                )
            return func(*args, **kwargs)

        return wrapper

    return decorator


def fdr(pvalues, alpha=0.05):
    """
    Calculate the p-value cut-off to control for
    the false discovery rate (FDR) for multiple testing.

    If by controlling for FDR, all of n null hypotheses
    are rejected, the conservative Bonferroni bound (alpha/n)
    is returned instead.

    Parameters
    ----------
    pvalues     : array
                  (n, ), p values for n multiple tests.
    alpha       : float, optional
                  Significance level. Default is 0.05.

    Returns
    -------
                : float
                  Adjusted criterion for rejecting the null hypothesis.
                  If by controlling for FDR, all of n null hypotheses
                  are rejected, the conservative Bonferroni bound (alpha/n)
                  is returned.

    Notes
    -----
    For technical details see :cite:`Benjamini:2001` and :cite:`Castro:2006tz`.

    Examples
    --------
    >>> import libpysal
    >>> import numpy as np
    >>> np.random.seed(10)
    >>> w = libpysal.io.open(libpysal.examples.get_path("stl.gal")).read()
    >>> f = libpysal.io.open(libpysal.examples.get_path("stl_hom.txt"))
    >>> y = np.array(f.by_col['HR8893'])
    >>> from esda import Moran_Local
    >>> from esda import fdr
    >>> lm = Moran_Local(
    ...     y,
    ...     w,
    ...     transformation="r",
    ...     permutations=999,
    ...     seed=12345,
    ...     alternative='two-sided',
    ... )
    >>> fdr(lm.p_sim, 0.1)
    0.001282051282051282

    Return the conservative Bonferroni bound

    >>> fdr(lm.p_sim, 0.05)
    0.000641025641025641
    """

    n = len(pvalues)
    p_sort = np.sort(pvalues)[::-1]
    index = np.arange(n, 0, -1)
    p_fdr = index * alpha / n
    search = p_sort < p_fdr
    sig_all = np.where(search)[0]
    if len(sig_all) == 0:
        return alpha / n
    else:
        return p_fdr[sig_all[0]]
