import pytest

from pyreactor.tensor import Tensor


def test_absolute():
    tensor = Tensor([-2, 0, 3], (3,))

    result = abs(tensor)

    assert result.shape == (3,)
    assert result.storage == [2, 0, 3]


def test_negation():
    tensor = Tensor([-2, 0, 3], (3,))

    result = -tensor

    assert result.shape == (3,)
    assert result.storage == [2, 0, -3]


def test_absolute_non_contiguous():
    tensor = Tensor(
        [-1, 2, -3, 4],
        (2, 2)
    ).T

    result = abs(tensor)

    assert result.shape == (2, 2)
    assert result.storage == [1, 3, 2, 4]


def test_negation_non_contiguous():
    tensor = Tensor(
        [1, -2, 3, -4],
        (2, 2)
    ).T

    result = -tensor

    assert result.shape == (2, 2)
    assert result.storage == [-1, -3, 2, 4]


def test_absolute_does_not_modify_input():
    tensor = Tensor([-1, 2, -3], (3,))

    result = abs(tensor)

    assert tensor.storage == [-1, 2, -3]
    assert result.storage == [1, 2, 3]
    assert result.storage is not tensor.storage


def test_negation_does_not_modify_input():
    tensor = Tensor([1, -2, 3], (3,))

    result = -tensor

    assert tensor.storage == [1, -2, 3]
    assert result.storage == [-1, 2, -3]
    assert result.storage is not tensor.storage