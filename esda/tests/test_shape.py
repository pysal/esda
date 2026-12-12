import geopandas
import numpy
import pytest
import shapely
from numpy import array, testing

import esda

pytest.importorskip("numba")


shape = array(
    [
        shapely.geometry.Polygon(
            [
                (0, 0),
                (0.25, 0.25),
                (0, 0.5),
                (0.25, 0.75),
                (0, 1),
                (1.25, 1),
                (0.75, 0.5),
                (1.25, 0),
            ]
        )
    ]
)

ATOL = 0.001

## for a hole/multipart testbench:

test_geom_translated = shapely.from_wkt(
    [
        "POLYGON (("
        "-3.1823503126754247 0.085191513232644, "
        "-3.2545854200972997 0.271135116748269, "
        "-3.2472001661910497 0.296769882373269, "
        "-3.2779008497847997 0.3333146821779565, "
        "-3.286461030448862 0.4668824922365502, "
        "-3.312919770683237 0.4887788545412377, "
        "-3.308738862480112 0.5528352510256127, "
        "-3.271751557792612 0.6005037080568627, "
        "-3.2749711622847997 0.6791780244631127, "
        "-3.301475678886362 0.7266938936037377, "
        "-3.3279496779097997 0.7266252290529565, "
        "-3.3439103712691747 0.8217256318849877, "
        "-3.385307465995737 0.9057634126467065, "
        "-3.385490571464487 1.0868776094240502, "
        "-3.4014665236129247 1.1563432466310815, "
        "-3.3219682325972997 1.1584108125490502, "
        "-3.3168107618941747 1.328538681201394, "
        "-3.2181779493941747 1.3360688936037377, "
        "-3.2150346388472997 1.4000871431154565, "
        "-3.1089555372847997 1.4057023774904565, "
        "-3.105888520683237 1.9232576143068627, "
        "-2.702140962089487 1.9063203584474877, "
        "-2.7046891798629247 0.8271501313967065, "
        "-2.749656831230112 0.7665956270021752, "
        "-2.671684419120737 0.5808656465334252, "
        "-2.8658219923629247 0.3313920747560815, "
        "-2.9108354200972997 0.1093156587404565, "
        "-3.1823503126754247 0.085191513232644"
        "))"
    ]
)[0]

test_simple = shapely.difference(
    shapely.box(-1, 0, -2, 1), shapely.box(-1, 0, -1.5, 0.5)
)

test_mp = shapely.union(shapely.box(-1, -1, -1.5, -2), shapely.box(0, -1, 1.25, -2))

test_hole = shapely.difference(
    shapely.box(0, 0, 1.81, 1.81), shapely.box(0.8, 0.8, 1.6, 1.6)
)

test_mp_hole = shapely.union(
    shapely.transform(
        test_hole, lambda x: numpy.column_stack((-x[:, 0] + 3, x[:, 1] * 0.5 + 3))
    ),
    shapely.transform(test_hole, lambda x: numpy.column_stack((x[:, 0] + 4, x[:, 1]))),
)

testbench = geopandas.GeoDataFrame(
    geometry=[test_geom_translated, test_simple, test_mp, test_hole, test_mp_hole]
).reset_index()
testbench["name"] = ["Hanock County", "Simple", "Multi", "Single Hole", "Multi Hole"]

# Create grid for testing of moment_of_inertia_regions
tmp_geoms = []
for i in range(8):
    for j in range(8):
        tmp_geoms.append(shapely.box(i, j, i + 1, j + 1))
tmp_geoseries = geopandas.GeoSeries(tmp_geoms)
# fmt: off
regions = [
    1, 1, 1, 2, 2, 2, 3, 3,
    1, 1, 4, 4, 2, 2, 3, 3,
    1, 4, 4, 4, 4, 2, 3, 3,
    4, 4, 4, 4, 4, 4, 3, 3,
    4, 4, 4, 4, 4, 4, 3, 3,
    2, 4, 4, 4, 4, 2, 3, 3,
    2, 2, 4, 4, 2, 2, 3, 3,
    2, 2, 2, 2, 2, 2, 3, 3,
]
# fmt: on
region_lookup = {
    1: "1 - Triangle region",
    2: "2 - Discontiguous region",
    3: "3 - Skinny region",
    4: "4 - Circle-ish region",
}
region_names = [region_lookup[i] for i in regions]
masses = [10, 20, 30, 40, 50] * 13
masses = masses[:-1]
test_region_8x8 = geopandas.GeoDataFrame(
    {"region_name": region_names, "mass": masses, "geometry": tmp_geoms}
)


def test_boundary_amplitude():
    observed = esda.shape.boundary_amplitude(shape)
    testing.assert_allclose(observed, 0.844527, atol=ATOL)


def test_convex_hull_ratio():
    observed = esda.shape.convex_hull_ratio(shape)
    testing.assert_allclose(observed, 0.7, atol=ATOL)


def test_length_width_diff():
    observed = esda.shape.length_width_diff(shape)
    testing.assert_allclose(observed, -0.25, atol=ATOL)


def test_radii_ratio():
    observed = esda.shape.radii_ratio(shape)
    testing.assert_allclose(observed, 0.659366, atol=ATOL)


def test_diameter_ratio():
    observed = esda.shape.diameter_ratio(shape)
    testing.assert_allclose(observed, 0.8, atol=ATOL)


def test_iaq():
    observed = esda.shape.isoareal_quotient(shape)
    testing.assert_allclose(observed, 0.622314, atol=ATOL)


def test_ipq():
    observed = esda.shape.isoperimetric_quotient(shape)
    testing.assert_allclose(observed, 0.387275, atol=ATOL)


def test_moment_of_inertia():
    observed = esda.shape.moment_of_inertia(testbench.geometry)
    testing.assert_allclose(
        observed,
        [0.23480628, 0.11458333, 1.57459077, 1.58210246, 14.18946959],
        atol=ATOL,
    )


def test_moment_of_inertia_projected_coordinates():
    x, y = 310_000, 7_200_000
    rectangle = shapely.box(x, y, x + 2, y + 1)
    # Polar moment of a rectangle about its centroid is A * (w**2 + h**2) / 12.
    testing.assert_allclose(esda.shape.moment_of_inertia([rectangle]), [5 / 6])
    testing.assert_allclose(
        esda.shape.moment_of_inertia([rectangle], ref_pt=(x, y)), [10 / 3]
    )


def test_moment_of_inertia_global_projected_coordinates():
    # Adjacent pieces must use the same origin, including the interior ring.
    x, y = 310_000, 7_200_000
    left = shapely.box(x, y, x + 2, y + 4)
    right = shapely.box(x + 2, y, x + 4, y + 4)
    hole = shapely.box(x + 0.5, y + 1, x + 1.5, y + 3)
    pieces = [left.difference(hole), right]
    # Subtract the hole's moment about the center of the enclosing square.
    expected = 4**4 / 6 - (5 / 6 + 2)
    observed = esda.shape.moment_of_inertia_global(pieces, ref_pt=(x + 2, y + 2))
    testing.assert_allclose(observed, expected)


def test_moment_of_inertia_distant_pieces():
    # Each square has a representable area, even when the distance between
    # them is large enough to lose that area in a shared coordinate frame.
    d, width = 10_000_000, 0.125
    left = shapely.box(-d, -d, -d + width, -d + width)
    right = shapely.box(d, d, d + width, d + width)
    expected = width**4 / 3 + 4 * width**2 * d**2
    for pieces in ([left, right], [right, left]):
        testing.assert_allclose(
            esda.shape.moment_of_inertia_global(pieces), expected, rtol=1e-12
        )


def test_moment_of_inertia_empty_ring_before_polygon():
    pieces = [shapely.Polygon(), shapely.box(0, 0, 2, 1)]
    testing.assert_allclose(esda.shape.moment_of_inertia_global(pieces), 5 / 6)


def test_moment_of_inertia_normalized():
    observed = esda.shape.moment_of_inertia(testbench.geometry, normalize=True)
    testing.assert_allclose(
        observed,
        [0.58666692, 0.78130608, 0.30954837, 0.69905169, 0.175372],
        atol=ATOL,
    )


def test_moment_of_inertia_about_origin():
    observed = esda.shape.moment_of_inertia(testbench.geometry, ref_pt=(0, 0))
    testing.assert_allclose(
        observed,
        [9.53818256, 2.25, 5.52604167, 5.24375414, 87.06458556],
        atol=ATOL,
    )


def test_moment_of_inertia_global():
    observed = esda.shape.moment_of_inertia_global(testbench)
    testing.assert_allclose(observed, 84.31724299486667, atol=ATOL)


# mir refers to `moment_of_inertia_regions`
def test_mir_with_regions():
    observed = numpy.asarray(
        esda.shape.moment_of_inertia_regions(test_region_8x8, regions=regions)
    )
    testing.assert_allclose(
        observed,
        [7.66666667, 205.22222222, 90.66666667, 96.0],
        atol=ATOL,
    )


def test_mir_with_region_col():
    observed = numpy.asarray(
        esda.shape.moment_of_inertia_regions(test_region_8x8, regions="region_name")
    )
    testing.assert_allclose(
        observed,
        [7.66666667, 205.22222222, 90.66666667, 96.0],
        atol=ATOL,
    )


def test_mir_with_regions_normalized():
    observed = numpy.asarray(
        esda.shape.moment_of_inertia_regions(
            test_region_8x8, normalize=True, regions=regions
        )
    )
    testing.assert_allclose(
        observed,
        [0.74733625, 0.25127007, 0.44937866, 0.95492966],
        atol=ATOL,
    )


def test_mir_with_weights():
    observed = numpy.asarray(
        esda.shape.moment_of_inertia_regions(test_region_8x8, weights=masses)
    )
    # fmt: off
    testing.assert_allclose(
        observed,
        [
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667,
        ],
        atol=ATOL,
    )
    # fmt: on


def test_mir_with_weight_col():
    observed = numpy.asarray(
        esda.shape.moment_of_inertia_regions(test_region_8x8, weights="mass")
    )
    # fmt: off
    testing.assert_allclose(
        observed,
        [
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667, 8.33333333,
            1.66666667, 3.33333333, 5.        , 6.66666667,
        ],
        atol=ATOL,
    )
    # fmt: on


def test_mir_with_weights_normalized():
    observed = numpy.asarray(
        esda.shape.moment_of_inertia_regions(
            test_region_8x8, normalize=True, weights=masses
        )
    )
    testing.assert_allclose(
        observed,
        esda.shape.moment_of_inertia(test_region_8x8, normalize=True),
        atol=ATOL,
    )


def test_mir_with_regions_and_weights():
    observed = numpy.asarray(
        esda.shape.moment_of_inertia_regions(
            test_region_8x8, regions=regions, weights=masses
        )
    )
    testing.assert_allclose(
        observed,
        [189.50980392, 6185.74074074, 2709.58333333, 2771.57276995],
        atol=ATOL,
    )


def test_mir_with_regions_and_ref_pts():
    ref_pt = {1: (2, 0.5), 2: (1, 5), 3: (7, 7), 4: (5, 2)}
    observed = numpy.asarray(
        esda.shape.moment_of_inertia_regions(
            test_region_8x8, ref_pt=ref_pt, regions=regions
        )
    )
    testing.assert_allclose(
        observed,
        [14.5, 520.0, 234.66666667, 144.0],
        atol=ATOL,
    )


def test_second_areal_moment():
    with pytest.warns(
        DeprecationWarning,
        match=(
            "`second_areal_moment` is deprecated and "
            "will be removed in a future version"
        ),
    ):
        observed = esda.shape.second_areal_moment(testbench.geometry)
    testing.assert_allclose(
        observed,
        [0.23480628, 0.11458333, 1.57459077, 1.58210246, 14.18946959],
        atol=ATOL,
    )


def test_moa():
    with (
        pytest.warns(
            DeprecationWarning,
            match=(
                "`second_areal_moment` is deprecated and "
                "will be removed in a future version"
            ),
        ),
        pytest.warns(
            DeprecationWarning,
            match="`moa_ratio` is deprecated and will be removed in a future version.",
        ),
    ):
        observed = esda.shape.moa_ratio(shape)
    testing.assert_allclose(observed, 5.35261, atol=ATOL)


def test_nmi():
    observed = esda.shape.nmi(shape)
    testing.assert_allclose(observed, 0.802796, atol=ATOL)


def test_mbc():
    observed = esda.shape.minimum_bounding_circle_ratio(shape)
    testing.assert_allclose(observed, 0.434765, atol=ATOL)


def test_reflexive_angle_ratio():
    observed = esda.shape.reflexive_angle_ratio(shape)
    testing.assert_allclose(observed, 3 / 8, atol=ATOL)


def test_fractal_dimension():
    r = [
        esda.shape.fractal_dimension(shape, support=support)[0]
        for support in ("hex", "square", "circle")
    ]
    testing.assert_allclose(r, [0.218144, -4.29504, 0.257882], atol=ATOL)


def test_squareness():
    observed = esda.shape.squareness(shape)
    testing.assert_allclose(observed, 0.493094, atol=ATOL)


def test_rectangularity():
    observed = esda.shape.rectangularity(shape)
    testing.assert_allclose(observed, 0.7, atol=ATOL)


def test_shape_index():
    observed = esda.shape.shape_index(shape)
    testing.assert_allclose(observed, 0.659366, atol=ATOL)


def test_equivalent_rectangular_index():
    observed = esda.shape.equivalent_rectangular_index(shape)
    testing.assert_allclose(observed, 0.706581, atol=ATOL)


def test_form_factor():
    observed = esda.shape.form_factor(shape, array([2]))
    testing.assert_allclose(observed, 0.602535, atol=ATOL)
