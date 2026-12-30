import importlib

import geopandas
import numpy
import pandas
import pytest
from libpysal import examples, weights
from packaging.version import Version
from sklearn.metrics.pairwise import haversine_distances

from ..topo import isolation, prominence, to_elevation

mpl_available = False
if importlib.util.find_spec("matplotlib"):
    mpl_available = True
    from matplotlib import __version__ as mpl_version
    from matplotlib.testing.decorators import image_comparison

    MPL_GE_311 = Version(mpl_version) >= Version("3.11")


class TestTopo:
    def setup_method(self):
        self.points = numpy.array(
            [[0, 0], [0, 1], [1, 1], [2, 0.5], [0.5, 0.5], [0.75, 0]]
        )
        self.marks = numpy.array([-1, 0.5, 1, 2, 3, 1.25])
        self.cxn = weights.Voronoi(self.points, use_index=False)

    def test_prominence_valid(self):
        w = self.cxn
        marks = self.marks

        prom = prominence(marks, w, verbose=False, progressbar=False)

        assert numpy.isnan(prom).sum().item() == 3
        assert (prom == 0).sum().item() == 1
        assert prom[-2] == 1.75
        assert prom[-3] == 0.75

        marks2 = marks.copy()
        marks2[-2] = -3

        prom = prominence(marks2, w, verbose=False, progressbar=False)

        assert prom[~numpy.isnan(prom)].max() == 5
        assert prom[~numpy.isnan(prom)].min() == 0
        assert numpy.isnan(prom).sum() == 3

    def test_prominence_options(self):
        marks = self.marks
        cxn = self.cxn

        default = prominence(marks, cxn)
        retvals = prominence(marks, cxn, return_all=True)
        middle = prominence(marks, cxn, middle="median")

        assert isinstance(default, numpy.ndarray)
        assert isinstance(retvals, pandas.DataFrame)
        numpy.testing.assert_array_equal(default, retvals.prominence.values)
        assert not numpy.allclose(default, middle)

    def test_isolation_options(self):
        pytest.importorskip("rtree")

        marks = self.marks
        points = self.points
        default = isolation(marks, points)
        retvals = isolation(marks, points, return_all=True)
        metrics = isolation(marks, points, metric="haversine")
        middle = isolation(marks, points, middle="median")

        assert isinstance(default, numpy.ndarray)
        assert isinstance(retvals, pandas.DataFrame)
        numpy.testing.assert_array_equal(default, retvals.isolation)
        assert not numpy.allclose(default, metrics)
        assert not numpy.allclose(default, middle)

    def test_isolation_haversine(self):
        pytest.importorskip("rtree")

        # (longitude, latitude) of Delhi, Mumbai and Colombo
        points = numpy.array([[77.21, 28.61], [72.88, 19.08], [79.86, 6.93]])

        iso = isolation(
            numpy.array([3, 2, 1]), points, metric="haversine", return_all=True
        )

        assert iso.parent_index.tolist()[1:] == [0, 1]
        expected = haversine_distances(numpy.radians(points[:, ::-1]))[[1, 2], [0, 1]]
        numpy.testing.assert_allclose(iso.isolation[1:], expected * 6371)

    def test_isolation_valid(self):
        # results should be valid

        pytest.importorskip("rtree")

        marks = self.marks
        points = self.points

        iso = isolation(marks, points, return_all=True).assign(marks=marks)

        assert iso.loc[0, "index"] == 0
        assert numpy.isnan(iso.loc[4, "parent_rank"])
        assert (iso.dropna().parent_index == 4).all()
        assert (
            iso.sort_values("marks", ascending=False).index
            == (iso.sort_values("rank").index)
        ).all()
        assert iso.loc[3, "isolation"] == 1.5
        assert iso.loc[2, "gap"] == (
            marks[iso.loc[2, "parent_index"].astype(int)] - marks[2]
        )

        marks2 = self.marks.copy()
        marks2[-2] = 0

        iso = isolation(marks2, points, return_all=True).assign(marks=marks2)

        assert iso.loc[0, "index"] == 0
        assert numpy.isnan(iso.loc[3, "parent_index"])
        assert (iso.dropna().parent_index == [4, 2, 5, 5, 3]).all()
        assert (
            iso.sort_values("marks", ascending=False).index
            == (iso.sort_values("rank").index)
        ).all()
        assert iso.loc[1, "isolation"] == 1
        assert iso.loc[2, "gap"] == (
            marks2[iso.loc[2, "parent_index"].astype(int)] - marks2[2]
        )

    def test_to_elevation(self):
        onedim = to_elevation(self.marks)
        twodim = to_elevation(self.points)
        random = to_elevation(numpy.random.normal(size=(100, 4)))

        assert onedim.ndim == 1
        assert onedim.min() == 0
        assert onedim.max() == 4
        shift = self.marks - self.marks.min()
        assert (onedim == shift).all()

        assert twodim.ndim == 1
        assert twodim.min() == 0
        assert twodim.max() > 1

        assert random.ndim == 1
        assert random.min() >= 0
        assert random.max() >= 0


@pytest.mark.skipif(not MPL_GE_311, reason="text plotting change in 3.11")
@pytest.mark.skipif(not mpl_available, reason="matplotlib needed for this test")
@image_comparison(["topo4x1"], extensions=["png"], tol=1.0)
def test_plots():
    pytest.importorskip("rtree")
    plt = pytest.importorskip("matplotlib.pyplot")

    current_cmap = plt.get_cmap("twilight")
    current_cmap.set_bad(color="lightgrey")

    data = (
        geopandas.read_file(examples.get_path("NAT.shp"))
        .query('STATE_NAME == "Illinois"')
        .reset_index()
        .to_crs(3857)
    )
    coordinates = numpy.column_stack((data.centroid.x, data.centroid.y))
    gini = data[["GI89"]].values.flatten()
    contig_graph = weights.Rook.from_dataframe(data, use_index=False)

    iso = isolation(gini, coordinates, return_all=True)
    prom = prominence(gini, contig_graph)

    f, ax = plt.subplots(1, 4)
    for i in range(4):
        data.plot(color="lightgrey", ax=ax[i])
        ax[i].axis("off")

    data.plot(iso.gap, ax=ax[1], cmap=current_cmap)
    data.plot(iso.isolation, ax=ax[2], cmap=current_cmap)
    data.plot(prom, ax=ax[3], cmap=current_cmap)
    data.plot("GI89", ax=ax[0], cmap=current_cmap)
    ax[0].set_title("Variable")
    ax[1].set_title("Relief")
    ax[2].set_title("Isolation")
    ax[3].set_title("Prominence")
