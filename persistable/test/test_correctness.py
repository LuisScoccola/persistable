import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from persistable import Persistable


def test_subsample_identical_rows():
    subprocess.run(
        [sys.executable, "-c", """
import numpy as np
from persistable import Persistable
model = Persistable(np.zeros((4, 2)), subsample=2)
np.testing.assert_array_equal(model.cluster(1, [0, 0], [1, 0]), [0, 0, 0, 0])
"""],
        timeout=10,
        check=True,
    )


def test_subsample_preserves_approximate_grid_size():
    points = np.arange(64, dtype=float).reshape(-1, 1) / 4
    model = Persistable(points, subsample=32)
    np.testing.assert_array_equal(
        np.unique(model.cluster(16, [0, 0], [0.125, 0])), np.arange(16)
    )


@pytest.mark.filterwarnings("error")
def test_subsample_preserves_grid_partition():
    points = np.array([-3.7, -2.5, -2.3, 2.1, 3.3, 3.8]).reshape(-1, 1)
    model = Persistable(points, subsample=2)
    np.testing.assert_array_equal(model.cluster(2, [0, 0], [2, 0]), [0, 0, 0, 1, 1, 1])


@pytest.mark.filterwarnings("error")
def test_subsample_accepts_minimum_signed_coordinate():
    points = np.array([[np.iinfo(np.int64).min], [0], [0]], dtype=np.int64)
    model = Persistable(points, subsample=2, n_jobs=1)
    labels = model.cluster(2, [0, 0], [1, 0])
    assert labels[0] >= 0 and labels[1] >= 0
    assert labels[0] != labels[1] == labels[2]


def test_subsample_accepts_numeric_object_coordinates():
    points = np.arange(-2, 3).reshape(-1, 1).astype(object)
    model = Persistable(points, subsample=4, n_jobs=1)
    assert model._subsample == 3
    np.testing.assert_array_equal(model.cluster(1, [0, 0], [10, 0]), np.zeros(5, dtype=int))


def test_subsample_fallback_with_fewer_distinct_points():
    points = np.array([[0.0], [0.0], [1.0], [1.0]])
    model = Persistable(points, subsample=3, n_jobs=1)
    np.testing.assert_array_equal(model.cluster(2, [0, 0], [0.5, 0]), [0, 0, 1, 1])


def test_subsample_fallback_preserves_representatives_when_distances_underflow():
    points = np.array([[0.0], [1e-200], [2e-200], [1.0]])
    model = Persistable(points, subsample=3, n_neighbors=1)
    np.testing.assert_array_equal(model.cluster(2, [0, 0.2], [0.25, 0.2]), [0, 0, 0, 1])


def test_subsample_does_not_change_random_state():
    state = np.random.get_state()
    try:
        expected = np.random.RandomState(123).randint(1_000_000)
        np.random.seed(123)
        Persistable(np.arange(8, dtype=float).reshape(-1, 1), metric="euclidean", subsample=3)
        assert np.random.randint(1_000_000) == expected
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize("metric", ["euclidean", "precomputed"])
def test_full_subsample_keeps_all_points(metric, monkeypatch):
    import persistable.persistable as implementation

    points = np.arange(3, dtype=float).reshape(-1, 1)
    data = cdist(points, points) if metric == "precomputed" else points

    def unexpected_subsample(size, *args, **kwargs):
        pytest.fail(f"Full-size request reached the native sampler with {size=}")

    monkeypatch.setattr(implementation, "close_subsample_fast_metric", unexpected_subsample)
    monkeypatch.setattr(implementation, "close_subsample_distance_matrix", unexpected_subsample)
    model = Persistable(data, metric=metric, subsample=3)
    np.testing.assert_array_equal(model.cluster(3, [0, 0], [0.5, 0]), [0, 1, 2])


def test_zero_subsample_is_rejected(monkeypatch):
    import persistable.persistable as implementation

    def unexpected_subsample(*args, **kwargs):
        pytest.fail("Zero-size request reached the native sampler")

    monkeypatch.setattr(implementation, "close_subsample_fast_metric", unexpected_subsample)
    with pytest.raises(ValueError, match="subsample"):
        Persistable(np.arange(4, dtype=float).reshape(-1, 1), metric="euclidean", subsample=0)
