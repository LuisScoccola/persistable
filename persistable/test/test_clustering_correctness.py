import json
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from sklearn.metrics.pairwise import euclidean_distances

from persistable import FilteredGraph, Persistable


@pytest.fixture
def interactive_class():
    pytest.importorskip("dash")
    from persistable import PersistableInteractive

    return PersistableInteractive


def test_singleton_cluster():
    model = Persistable(np.zeros((1, 2)))
    np.testing.assert_array_equal(model.cluster(1, [0, 0], [1, 0]), [0])


@pytest.mark.parametrize("weights", [
    [3, 10, 3],
    np.array([3, 10, 3], dtype=object),
    [Fraction(3), Fraction(10), Fraction(3)],
    [Decimal(3), Decimal(10), Decimal(3)],
])
def test_weight_at_exact_density_cutoff(weights):
    points = np.array([[0.0], [10.0], [20.0]])
    model = Persistable(points, measure=weights, n_jobs=1)
    labels = model.cluster(3, [0, 3 / 16], [2, 3 / 16])
    np.testing.assert_array_equal(labels, [0, 1, 2])


@pytest.mark.parametrize("weights,cutoff", [
    ([1, 2, 7], float(np.float32(0.1))),
    ([1, 1, 16777215], 2 ** -24),
])
@pytest.mark.filterwarnings("error")
def test_float32_weights_preserve_inclusive_density(weights, cutoff):
    points = np.array([[0.0], [10.0], [20.0]])
    model = Persistable(points, measure=np.array(weights, dtype=np.float32), n_jobs=1)

    np.testing.assert_array_equal(model.cluster(3, [0, cutoff], [1, cutoff]), [0, 1, 2])


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(float).nmant,
    reason="requires more mantissa bits than double precision",
)
def test_vertical_cut_excludes_longdouble_distance_above_radius():
    above = np.nextafter(np.longdouble(1), np.longdouble(2))
    distances = np.array([[0, 0.5, 1.4], [0.5, 0, above], [1.4, above, 0]], dtype=np.longdouble)
    model = Persistable(distances, metric="precomputed", n_jobs=1)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_array_equal(model.cluster(2, [1, 1], [1, 0]), [0, 0, 1])
    with pytest.warns(UserWarning, match="n_clusters is larger than the number of gaps"):
        np.testing.assert_array_equal(model.cluster(2, [above, 1], [above, 0]), [0, 0, 0])


def test_horizontal_density_cut_preserves_decimal_endpoint():
    points = np.array([[0.0], [10.0], [20.0]])
    model = Persistable(points, measure=[1, 2, 1], n_jobs=1)
    exact = Decimal("0.25")
    above = exact.next_plus()

    np.testing.assert_array_equal(model.cluster(3, [0, exact], [1, exact]), [0, 1, 2])
    with pytest.warns(UserWarning, match="n_clusters is larger than the number of gaps"):
        np.testing.assert_array_equal(model.cluster(3, [0, above], [1, above]), [-1, 0, -1])


@pytest.mark.parametrize("mode", ["conservative", "exhaustive"])
def test_tied_cutoff_excludes_all_tied_bars(mode):
    graph = FilteredGraph(np.ones(3), np.array([[0, 1], [1, 2]]), np.full(2, 2.0))
    with pytest.warns(UserWarning, match="gap selected is too small"):
        labels = graph.persistence_based_flattening(2, flattening_mode=mode)
    np.testing.assert_array_equal(labels, [0, 0, 0])


@pytest.mark.parametrize("mode", ["conservative", "exhaustive"])
def test_tied_infinite_cutoff_excludes_all_tied_bars(mode):
    graph = FilteredGraph(np.zeros(2), np.empty((0, 2), dtype=int), np.empty(0))
    with pytest.warns(UserWarning, match="gap selected is too small"):
        labels = graph.persistence_based_flattening(1, flattening_mode=mode)
    np.testing.assert_array_equal(labels, [-1, -1])


def test_edgeless_graph_clusters():
    graph = FilteredGraph(np.zeros(2), np.empty((0, 2), dtype=int), np.empty(0))
    np.testing.assert_array_equal(graph.persistence_based_flattening(2), [0, 1])


@pytest.mark.parametrize("count,large", [(1, False), (4, False), (4, True)])
def test_degenerate_data_has_positive_plot_range(count, large, monkeypatch, interactive_class):
    import dash
    from persistable.persistable_interactive import MAX_DIST_SCALE

    ui = interactive_class(Persistable(np.zeros((count, 2))))
    if large:
        monkeypatch.setattr("persistable.persistable._MANY_POINTS", count - 1)
    ui._app = dash.Dash(__name__)
    ui._layout_gui(None)
    response = ui._app.server.test_client().get("/_dash-layout")
    assert response.status_code == 200

    scales = []

    def collect_scale(node):
        if node.get("id") == MAX_DIST_SCALE:
            scales.append(node["value"])
        return node

    json.loads(response.data, object_hook=collect_scale)
    assert scales == [1.0]


@pytest.mark.parametrize("metric", ["minkowski", "precomputed"])
def test_float32_cluster_matches_float64(metric):
    points = np.zeros((4, 61))
    points[:, 0] = [0, 1, 10, 11]
    data = cdist(points, points) if metric == "precomputed" else points
    narrow = data.astype(np.float32)
    args = (2, [0, 0], [5, 0])
    np.testing.assert_array_equal(
        Persistable(narrow, metric=metric).cluster(*args),
        Persistable(data, metric=metric).cluster(*args),
    )


def test_precomputed_distances_accept_and_average_roundoff():
    points = np.array([[0.0], [1.0], [10.0], [11.0]])
    distances = euclidean_distances(points)
    midpoint = np.nextafter(distances[1, 0], np.inf)
    distances[0, 1] = np.nextafter(midpoint, np.inf)
    original = distances.copy()

    model = Persistable(distances, metric="precomputed")

    symmetric = original.copy()
    symmetric[0, 1] = symmetric[1, 0] = midpoint
    np.testing.assert_array_equal(model._mpspace._dist_mat, symmetric)
    np.testing.assert_array_equal(distances, original)
    np.testing.assert_array_equal(model.cluster(2, [0, 0], [5, 0]), [0, 0, 1, 1])


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("a,b,expected", [
    (np.finfo(np.double).smallest_subnormal, 2 * np.finfo(np.double).smallest_subnormal,
     2 * np.finfo(np.double).smallest_subnormal),
    (np.nextafter(np.finfo(np.double).max, 0), np.finfo(np.double).max,
     np.nextafter(np.finfo(np.double).max, 0)),
])
def test_precomputed_distance_midpoint_rounds_correctly(a, b, expected):
    distances = np.array([[0, a], [b, 0]])
    model = Persistable(distances, metric="precomputed")
    np.testing.assert_array_equal(model._mpspace._dist_mat, [[0, expected], [expected, 0]])


def test_precomputed_distances_use_all_neighbors_by_default():
    points = np.arange(201, dtype=float).reshape(-1, 1)
    model = Persistable(cdist(points, points), metric="precomputed")
    np.testing.assert_array_equal(model.cluster(1, [0, 1], [np.inf, 1]), np.zeros(201, dtype=int))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("input_type", ["ndarray", "dataframe", "list"])
def test_precomputed_vertical_cut_uses_full_matrix_with_explicit_neighbors(input_type):
    points = np.array([[0.0], [1.0], [10.0], [11.0]])
    distances = cdist(points, points)
    if input_type == "dataframe":
        distances = pytest.importorskip("pandas").DataFrame(distances)
    elif input_type == "list":
        distances = distances.tolist()
    model = Persistable(distances, metric="precomputed", n_neighbors=1)
    np.testing.assert_array_equal(model.cluster(2, [2, 0.5], [2, 0.3]), [0, 0, 1, 1])


@pytest.mark.parametrize("metric", ["minkowski", "precomputed"])
def test_horizontal_queries_respect_fitted_neighbors(metric):
    points = np.arange(4, dtype=float).reshape(-1, 1)
    data = cdist(points, points) if metric == "precomputed" else points
    model = Persistable(data, metric=metric, n_neighbors=1)
    np.testing.assert_array_equal(model.cluster(4, [0, 0.25], [0.5, 0.25]), [0, 1, 2, 3])
    density = np.nextafter(0.25, 1)
    expected = [-1, -1, -1, -1] if metric == "precomputed" else [0, 1, 2, 3]
    np.testing.assert_array_equal(model.cluster(4, [0, density], [0.5, density]), expected)


@pytest.mark.filterwarnings("error")
def test_horizontal_cut_with_truncated_neighbors_can_exclude_points():
    points = np.array([[0.0], [1.0], [20.0], [40.0]])
    model = Persistable(points, measure=[3, 3, 2, 2], n_neighbors=2)

    np.testing.assert_array_equal(model.cluster(1, [0, 0.55], [2, 0.55]), [0, 0, -1, -1])


def test_zero_weight_grid_defaults_look_only_at_supported_density():
    points = np.arange(4, dtype=float).reshape(-1, 1)
    model = Persistable(points, measure=[1, 0, 0, 0], n_neighbors=1)
    max_s, max_k = model._find_end()
    assert max_k == 0

    ss, ks, hf, _ = model._hilbert_function(0, max_s, max_k, 0, 4)
    np.testing.assert_array_equal(ks, [0])
    assert hf.shape == (4, 1)
    np.testing.assert_array_equal(hf[:, 0], np.where(ss < 1, 4, 1))

    rank_ss, rank_ks, ri, _, _ = model._rank_invariant(0, max_s, max_k, 0, 4)
    np.testing.assert_array_equal(rank_ss, ss)
    np.testing.assert_array_equal(rank_ks, ks)
    assert ri.shape == (4, 1, 4, 1)
    np.testing.assert_array_equal(ri[:, 0, :, 0], np.triu(np.broadcast_to(hf[:, 0], (4, 4))))


def test_point_cut_respects_fitted_neighbors(interactive_class):
    ui = interactive_class(Persistable(np.arange(4, dtype=float).reshape(-1, 1), n_neighbors=1))
    ui._parameters = {"point": [0.1, 0.5]}
    np.testing.assert_array_equal(ui.cluster(), [0, 1, 2, 3])


@pytest.mark.parametrize("matrix", [
    [[0, 1, 2], [1, 0, 2]], [[0, 1], [100, 0]], [[0, -1], [-1, 0]],
    [[0, np.inf], [np.inf, 0]], [[1, 0], [0, 0]],
    [[0, 1 + 1000j], [1 - 500j, 0]], [[0, 1 + 0j], [1 + 0j, 0]],
])
def test_invalid_distance_matrix_is_rejected(matrix):
    with pytest.raises(ValueError, match="distance matrix"):
        Persistable(np.array(matrix), metric="precomputed")


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(np.double).max,
    reason="requires a floating type with greater range than double precision",
)
@pytest.mark.filterwarnings("error")
def test_vertical_cut_accepts_distances_above_double_range():
    large = 2 * np.longdouble(np.finfo(np.double).max)
    distances = np.array([[0, 0.5, large], [0.5, 0, large], [large, large, 0]], dtype=np.longdouble)
    model = Persistable(distances, metric="precomputed")

    np.testing.assert_array_equal(model.cluster(2, [1, 1], [1, 0]), [0, 0, 1])


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(np.double).max,
    reason="requires a floating type with greater range than double precision",
)
@pytest.mark.filterwarnings("error")
def test_precomputed_distances_reject_asymmetry_above_double_range():
    largest = np.longdouble(np.finfo(np.double).max)
    distances = np.array([[0, 2 * largest], [3 * largest, 0]], dtype=np.longdouble)

    with pytest.raises(ValueError, match="distance matrix"):
        Persistable(distances, metric="precomputed")


@pytest.mark.parametrize("near, far", [(Fraction(1, 10**400), 1), (Decimal("1e-400"), 1), (0.25, 10**400)])
@pytest.mark.filterwarnings("error")
def test_vertical_cut_preserves_exact_object_distances(near, far):
    radius = 0.5
    distances = np.array([[0, near, far], [near, 0, far], [far, far, 0]], dtype=object)
    model = Persistable(distances, metric="precomputed")

    np.testing.assert_array_equal(model.cluster(2, [radius, 1], [radius, 0]), [0, 0, 1])


@pytest.mark.skipif(
    np.finfo(np.longdouble).smallest_subnormal >= np.finfo(np.double).smallest_subnormal,
    reason="requires a floating type with smaller subnormals than double precision",
)
@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75])
def test_precomputed_distances_preserve_nonzero_subnormals(fraction):
    smallest = np.finfo(np.double).smallest_subnormal
    distance = np.longdouble(smallest) * fraction
    distances = np.array([[0, distance], [distance, 0]], dtype=np.longdouble)

    model = Persistable(distances, metric="precomputed")
    assert model._mpspace._dist_mat[0, 1] == distance

    separated = 4 * distance
    distances = np.array([[0, distance, separated], [distance, 0, separated], [separated, separated, 0]])
    model = Persistable(distances, metric="precomputed")
    np.testing.assert_array_equal(model.cluster(2, [distance, 1], [distance, 0]), [0, 0, 1])


@pytest.mark.parametrize("measure", [
    [0, 0, 0, 0], [1, 2, 3, 4, 5], [-1, 2, 3, 4],
    [np.inf, 2, 3, 4], [[1], [2], [3], [4]],
])
def test_invalid_measure_is_rejected(measure):
    with pytest.raises(ValueError, match="measure"):
        Persistable(np.arange(4, dtype=float).reshape(-1, 1), measure=measure)


@pytest.mark.parametrize("weights", [
    [1.0, 2.0, 3.0, 4.0], [Fraction(1, 2), 1.0, Fraction(3, 2), 2.0],
])
@pytest.mark.parametrize("subsample", [None, 2])
def test_real_object_measure_matches_double_measure(weights, subsample):
    points = np.array([[0.0], [1.0], [10.0], [11.0]])
    distances = cdist(points, points)
    options = {"metric": "precomputed", "subsample": subsample}
    model = Persistable(distances, measure=np.array(weights, dtype=object), **options)
    reference = Persistable(distances, measure=np.array(weights, dtype=float), **options)
    np.testing.assert_allclose(model._mpspace._measure.astype(float), reference._mpspace._measure)
    args = (2, [0, 0], [5, 0])
    np.testing.assert_array_equal(model.cluster(*args), [0, 0, 1, 1])


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("measure", [
    np.array([1 + 4j, 2 + 0j]), np.array([1 + 0j, 2 + 0j]),
    np.array([np.complex128(1), 2.0], dtype=object),
])
def test_complex_measure_is_rejected_without_casting(measure):
    with pytest.raises(ValueError, match="real weight"):
        Persistable(np.array([[0.0], [1.0]]), measure=measure, n_jobs=1)


@pytest.mark.skipif(
    np.finfo(np.longdouble).minexp >= np.finfo(np.double).minexp,
    reason="requires a floating type with smaller exponents than double precision",
)
@pytest.mark.filterwarnings("error")
def test_negative_wide_measure_is_rejected_before_conversion():
    measure = np.array([np.longdouble("-1e-350"), 1])
    with pytest.raises(ValueError, match="nonnegative"):
        Persistable(np.array([[0.0], [1.0]]), measure=measure, n_jobs=1)


@pytest.mark.parametrize("weight", ["1e350", "1e-350"])
@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(np.double).max,
    reason="requires a floating type with greater range than double precision",
)
@pytest.mark.filterwarnings("error")
def test_wide_measure_is_normalized_before_conversion(weight):
    points = np.array([[0.0], [1.0]])
    measure = np.full(2, np.longdouble(weight))
    model = Persistable(points, measure=measure, n_jobs=1)
    np.testing.assert_array_equal(model._mpspace._measure, [0.5, 0.5])


@pytest.mark.parametrize("start,end", [
    ([0, np.nan], [1, np.nan]), ([0, 1], [np.inf, 0]),
])
def test_cluster_rejects_undefined_segment(start, end):
    model = Persistable(np.arange(4, dtype=float).reshape(-1, 1))
    with pytest.raises(ValueError, match="start and end"):
        model.cluster(1, start, end)


@pytest.mark.parametrize("start,end", [
    ([-1., 0.25], [8., 0.]), ([0., 0.25], [8., -0.1]), ([0., 1.1], [8., 0.]),
])
def test_cluster_accepts_finite_segments_extending_outside_the_data_domain(start, end):
    points = np.array([[-3.7], [-2.5], [-2.3], [2.1], [3.3], [3.8]])
    model = Persistable(points, n_jobs=1)
    labels = model.cluster(2, start, end)
    assert sorted(np.bincount(labels)) == [3, 3]
    assert len(set(labels[:3])) == len(set(labels[3:])) == 1


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("endpoint", [0, 1])
@pytest.mark.parametrize("dtype", [complex, object])
@pytest.mark.parametrize("imaginary", [0, 1])
def test_cluster_rejects_complex_segment(endpoint, dtype, imaginary):
    model = Persistable(np.array([[0.0], [1.0]]))
    segment = [[0, 0], [2, 0]]
    value = np.complex128(segment[endpoint][0] + imaginary * 1j)
    segment[endpoint] = np.array([value, 0], dtype=dtype)
    with pytest.raises(ValueError, match="real points"):
        model.cluster(1, *segment)


def test_cluster_accepts_true_as_one_cluster():
    model = Persistable(np.array([[0.0], [1.0], [10.0], [11.0]]))
    np.testing.assert_array_equal(model.cluster(True, [0, 0], [15, 0]), [0, 0, 0, 0])


@pytest.mark.parametrize("integer", [np.int64, np.uint64, np.array])
def test_integer_parameters_accept_index_objects(integer):
    points = np.array([[0.0], [1.0], [10.0], [11.0]])
    model = Persistable(points, n_neighbors=integer(4), subsample=integer(2), n_jobs=1)
    reference = Persistable(points, n_neighbors=4, subsample=2, n_jobs=1)
    segment = ([0, 0], [5, 0])
    np.testing.assert_array_equal(model.cluster(integer(2), *segment), reference.cluster(2, *segment))
    graph = FilteredGraph(np.zeros(2), np.array([[0, 1]]), np.ones(1))
    np.testing.assert_array_equal(graph.persistence_based_flattening(integer(1)), [0, 0])


def test_boxed_integer_cluster_count():
    model = Persistable(np.array([[0.0], [1.0], [10.0], [11.0]]), n_jobs=1)
    np.testing.assert_array_equal(model.cluster(np.array(2, dtype=object), [0, 0], [15, 0]), [0, 0, 1, 1])
    graph = FilteredGraph(np.zeros(2), np.array([[0, 1]]), np.ones(1))
    np.testing.assert_array_equal(graph.persistence_based_flattening(np.array(1, dtype=object)), [0, 0])


@pytest.mark.parametrize("edge_type", [int, Decimal, Fraction])
def test_filtered_graph_preserves_object_edge_indices_and_decimal_end(edge_type):
    vertices = np.array([0.0, 1.0, 3.0, 5.0])
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    values = np.array([2.0, 6.0, 10.0])
    boxed_edges = np.vectorize(edge_type, otypes=[object])(edges.tolist())
    model = FilteredGraph(vertices, boxed_edges, values, end=Decimal(13))
    reference = FilteredGraph(vertices, edges, values, end=13)
    np.testing.assert_array_equal(model.persistence_diagram(), reference.persistence_diagram())
    np.testing.assert_array_equal(
        model.persistence_based_flattening(2, "exhaustive"),
        reference.persistence_based_flattening(2, "exhaustive"),
    )


def test_numpy_boolean_cluster_count_retains_threshold_behavior():
    count = np.bool_(True)
    one_bar = Persistable(np.array([[0.0], [0.0]]), n_jobs=1)
    np.testing.assert_array_equal(one_bar.cluster(count, [0, 0], [2, 0]), [0, 0])
    two_bars = Persistable(np.array([[0.0], [1.0]]), n_jobs=1)
    with pytest.raises(TypeError, match="boolean negative"):
        two_bars.cluster(count, [0, 0], [2, 0])


@pytest.mark.parametrize("numeric", [float, Fraction])
def test_object_distance_matrix_matches_double_on_vertical_segment(numeric):
    points = np.array([[-3.7], [-2.5], [-2.3], [2.1], [3.3], [3.8]])
    distances = np.abs(points - points.T)
    weights = np.arange(1, 7)
    options = dict(metric="precomputed", measure=weights, n_jobs=1)
    matrix = np.vectorize(numeric, otypes=[object])(distances)
    model = Persistable(matrix, **options)
    reference = Persistable(distances, **options)
    args = (2, [2.1, 0.81], [2.1, 0])
    np.testing.assert_array_equal(model.cluster(*args), reference.cluster(*args))


def test_cluster_accepts_unbounded_horizontal_segment():
    model = Persistable(np.array([[0.0], [1.0], [10.0], [11.0]]))
    np.testing.assert_array_equal(model.cluster(2, [0, 0], [np.inf, 0]), [0, 0, 1, 1])


@pytest.mark.parametrize("kwargs,parameter", [
    ({"n_clusters": 1.5}, "n_clusters"), ({"flattening_mode": "typo"}, "flattening_mode"),
])
@pytest.mark.parametrize("graph", [False, True])
def test_invalid_flattening_parameters(kwargs, parameter, graph):
    args = {"n_clusters": 1, **kwargs}
    with pytest.raises(ValueError, match=parameter):
        if graph:
            FilteredGraph(np.zeros(2), np.array([[0, 1]]), np.ones(1)).persistence_based_flattening(**args)
        else:
            Persistable(np.array([[0.0], [1.0]])).cluster(start=[0, 0], end=[2, 0], **args)


def test_zero_width_graph_window_has_empty_diagram_and_no_clusters():
    graph = FilteredGraph(np.zeros(2), np.array([[0, 1]]), np.ones(1), start=0, end=0)
    assert graph.persistence_diagram().shape == (0, 2)
    np.testing.assert_array_equal(graph.persistence_based_flattening(1), [-1, -1])


def test_collapsed_segment_has_no_clusters():
    model = Persistable(np.arange(4, dtype=float).reshape(-1, 1))
    np.testing.assert_array_equal(model.cluster(1, [1, 0.5], [1, 0.5]), [-1, -1, -1, -1])


def test_duplicate_graph_edges_keep_earliest_appearance():
    graph = FilteredGraph(
        np.zeros(3), np.array([[0, 1], [1, 2], [0, 1], [1, 0]]), np.array([4.0, 3.0, 2.0, 1.0])
    )
    diagram = graph.persistence_diagram()
    np.testing.assert_array_equal(np.sort(diagram[:, 1]), [1.0, 3.0, np.inf])


@pytest.mark.parametrize("duplicate", [False, True])
@pytest.mark.filterwarnings("error")
def test_large_negative_integer_edge_survives_spanning_tree(duplicate):
    weight = -(2**62)
    vertices = np.array([weight - 4096, weight - 2048], dtype=np.int64)
    edges = np.array([[0, 1], [1, 0]] if duplicate else [[0, 1]])
    weights = np.array([weight, weight + 4096] if duplicate else [weight], dtype=np.int64)
    diagram = FilteredGraph(vertices, edges, weights).persistence_diagram()
    np.testing.assert_array_equal(np.sort(diagram[:, 1]), [weight, np.inf])


def test_point_cut_includes_edges_at_exact_radius(interactive_class):
    ui = interactive_class(Persistable(np.array([[0.0], [1.0], [10.0], [11.0]])))
    ui._parameters = {"point": [np.nextafter(1.0, 0), 0.25]}
    np.testing.assert_array_equal(ui.cluster(), [0, 1, 2, 3])
    ui._parameters = {"point": [1.0, 0.25]}
    np.testing.assert_array_equal(ui.cluster(), [0, 0, 1, 1])
