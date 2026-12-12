
import pytest

from pyreactor.tensor import Tensor


# -------------------------
# Equality
# -------------------------

def test_equal_tensor():
    a = Tensor([1, 2, 3], (3,))
    b = Tensor([1, 0, 3], (3,))

    result = a == b

    assert result.shape == (3,)
    assert result.storage == [True, False, True]


def test_equal_scalar():
    tensor = Tensor([1, 2, 1], (3,))

    result = tensor == 1

    assert result.storage == [True, False, True]


def test_equal_broadcasting():
    a = Tensor(
        [1, 2, 3, 4, 5, 6],
        (2, 3),
    )
    b = Tensor([1, 2, 3], (1, 3))

    result = a == b

    assert result.shape == (2, 3)
    assert result.storage == [
        True, True, True,
        False, False, False,
    ]


# -------------------------
# Not Equal
# -------------------------

def test_not_equal_tensor():
    a = Tensor([1, 2, 3], (3,))
    b = Tensor([1, 0, 3], (3,))

    result = a != b

    assert result.storage == [False, True, False]


def test_not_equal_scalar():
    tensor = Tensor([1, 2, 3], (3,))

    result = tensor != 2

    assert result.storage == [True, False, True]


# -------------------------
# Greater Than
# -------------------------

def test_greater_than_tensor():
    a = Tensor([3, 5, 2], (3,))
    b = Tensor([2, 5, 3], (3,))

    result = a > b

    assert result.storage == [True, False, False]


def test_greater_than_scalar():
    tensor = Tensor([1, 5, 8], (3,))

    result = tensor > 5

    assert result.storage == [False, False, True]


def test_reverse_greater_than():
    tensor = Tensor([1, 5, 8], (3,))

    result = 5 > tensor

    assert result.storage == [True, False, False]


# -------------------------
# Less Than
# -------------------------

def test_less_than_tensor():
    a = Tensor([1, 5, 8], (3,))
    b = Tensor([2, 5, 6], (3,))

    result = a < b

    assert result.storage == [True, False, False]


def test_less_than_scalar():
    tensor = Tensor([1, 5, 8], (3,))

    result = tensor < 5

    assert result.storage == [True, False, False]


def test_reverse_less_than():
    tensor = Tensor([1, 5, 8], (3,))

    result = 5 < tensor

    assert result.storage == [False, False, True]


# -------------------------
# Greater Than or Equal
# -------------------------

def test_greater_equal_tensor():
    a = Tensor([3, 5, 2], (3,))
    b = Tensor([2, 5, 3], (3,))

    result = a >= b

    assert result.storage == [True, True, False]


def test_greater_equal_scalar():
    tensor = Tensor([1, 5, 8], (3,))

    result = tensor >= 5

    assert result.storage == [False, True, True]


# -------------------------
# Less Than or Equal
# -------------------------

def test_less_equal_tensor():
    a = Tensor([1, 5, 8], (3,))
    b = Tensor([2, 5, 6], (3,))

    result = a <= b

    assert result.storage == [True, True, False]


def test_less_equal_scalar():
    tensor = Tensor([1, 5, 8], (3,))

    result = tensor <= 5

    assert result.storage == [True, True, False]


# -------------------------
# Broadcasting
# -------------------------

def test_comparison_broadcasting():
    a = Tensor(
        [1, 2, 3, 4, 5, 6],
        (2, 3),
    )
    b = Tensor([3, 4, 5], (3,))

    result = a < b

    assert result.shape == (2, 3)
    assert result.storage == [
        True, True, True,
        False, False, False,
    ]


# -------------------------
# Boolean Output
# -------------------------

@pytest.mark.parametrize(
    "operation",
    [
        lambda a, b: a == b,
        lambda a, b: a != b,
        lambda a, b: a > b,
        lambda a, b: a < b,
        lambda a, b: a >= b,
        lambda a, b: a <= b,
    ],
)
def test_comparison_returns_boolean_values(operation):
    a = Tensor([1, 2, 3], (3,))
    b = Tensor([2, 2, 2], (3,))

    result = operation(a, b)

    assert all(type(value) is bool for value in result.storage)


# -------------------------
# Non-contiguous Tensors
# -------------------------

def test_comparison_with_non_contiguous_tensor():
    a = Tensor(
        [1, 2, 3, 4, 5, 6],
        (2, 3),
    ).T

    b = Tensor(
        [1, 4, 2, 5, 3, 6],
        (3, 2),
    )

    result = a == b

    assert result.shape == (3, 2)
    assert result.storage == [True] * 6


def test_comparison_with_expanded_tensor():
    a = Tensor([1, 2, 3], (1, 3)).expand(2, 3)
    b = Tensor([1, 2, 3, 1, 2, 4], (2, 3))

    result = a == b

    assert result.shape == (2, 3)
    assert result.storage == [
        True, True, True,
        True, True, False,
    ]


# -------------------------
# Invalid Operand
# -------------------------

@pytest.mark.parametrize(
    "operation",
    [
        lambda a, b: a == b,
        lambda a, b: a != b,
        lambda a, b: a > b,
        lambda a, b: a < b,
        lambda a, b: a >= b,
        lambda a, b: a <= b,
    ],
)
def test_comparison_with_invalid_operand(operation):
    tensor = Tensor([1, 2, 3], (3,))

    with pytest.raises(TypeError):
        operation(tensor, "invalid")


# -------------------------
# Broadcasting Shape Error
# -------------------------

def test_comparison_with_incompatible_shapes():
    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([1, 2, 3], (3,))

    with pytest.raises(ValueError):
        a == b
