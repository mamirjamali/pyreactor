import pytest

from pyreactor.helper.broadcasting import broadcast_coordinate, broadcast_shape

def test_broadcast_shape_same():
    assert broadcast_shape((2, 3), (2, 3)) == (2, 3)


def test_broadcast_shape_vector():
    assert broadcast_shape((2, 3), (3,)) == (2, 3)


def test_broadcast_shape_column_vector():
    assert broadcast_shape((3, 1), (1, 4)) == (3, 4)


def test_broadcast_shape_multiple_dimensions():
    assert broadcast_shape((4, 1, 3), (1, 5, 1)) == (4, 5, 3)


def test_broadcast_shape_incompatible():
    with pytest.raises(ValueError):
        broadcast_shape((2, 3), (2,))


def test_broadcast_shape_scalar_shape():
    assert broadcast_shape((), (2, 3)) == (2, 3)


def test_broadcast_shape_both_scalars():
    assert broadcast_shape((), ()) == ()


def test_broadcast_coordinate_vector():
    assert broadcast_coordinate((1, 2), (3,)) == (2,)


def test_broadcast_coordinate_column():
    assert broadcast_coordinate((1, 2), (2, 1)) == (1, 0)


def test_broadcast_coordinate_multiple_dimensions():
    assert broadcast_coordinate(
        (3, 4, 2),
        (1, 4, 1)
    ) == (0, 4, 0)


def test_broadcast_coordinate_same_shape():
    assert broadcast_coordinate(
        (1, 2),
        (2, 3)
    ) == (1, 2)


def test_broadcast_coordinate_scalar():
    assert broadcast_coordinate((1, 2), ()) == ()