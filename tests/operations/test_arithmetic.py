import pytest

from pyreactor.tensor import Tensor

def test_add_tensor_tensor():
    a = Tensor([1, 2, 3], (3,))
    b = Tensor([4, 5, 6], (3,))

    result = a + b

    assert result.storage == [5, 7, 9]


def test_add_tensor_scalar():
    a = Tensor([1, 2, 3], (3,))

    result = a + 10

    assert result.storage == [11, 12, 13]


def test_radd_scalar_tensor():
    a = Tensor([1, 2, 3], (3,))

    result = 10 + a

    assert result.storage == [11, 12, 13]


def test_sub_tensor_tensor():
    a = Tensor([10, 20, 30], (3,))
    b = Tensor([1, 5, 10], (3,))

    result = a - b

    assert result.storage == [9, 15, 20]


def test_sub_tensor_scalar():
    a = Tensor([10, 20, 30], (3,))

    result = a - 5

    assert result.storage == [5, 15, 25]


def test_rsub_scalar_tensor():
    a = Tensor([1, 2, 3], (3,))

    result = 10 - a

    assert result.storage == [9, 8, 7]


def test_mul_tensor_tensor():
    a = Tensor([1, 2, 3], (3,))
    b = Tensor([4, 5, 6], (3,))

    result = a * b

    assert result.storage == [4, 10, 18]


def test_mul_tensor_scalar():
    a = Tensor([1, 2, 3], (3,))

    result = a * 3

    assert result.storage == [3, 6, 9]


def test_rmul_scalar_tensor():
    a = Tensor([1, 2, 3], (3,))

    result = 3 * a

    assert result.storage == [3, 6, 9]


def test_div_tensor_tensor():
    a = Tensor([10, 20, 30], (3,))
    b = Tensor([2, 4, 5], (3,))

    result = a / b

    assert result.storage == [5.0, 5.0, 6.0]


def test_div_tensor_scalar():
    a = Tensor([10, 20, 30], (3,))

    result = a / 2

    assert result.storage == [5.0, 10.0, 15.0]


def test_rdiv_scalar_tensor():
    a = Tensor([2, 4, 5], (3,))

    result = 20 / a

    assert result.storage == [10.0, 5.0, 4.0]


def test_add_non_contiguous_tensors():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = a[:, 1:]

    result = b + b

    assert result.shape == (2, 2)
    assert result.storage == [4, 6, 10, 12]


def test_sub_non_contiguous_tensors():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = a[:, 1:]

    result = b - 1

    assert result.storage == [1, 2, 4, 5]


def test_mul_non_contiguous_tensors():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = a[:, 1:]

    result = b * 2

    assert result.storage == [4, 6, 10, 12]


def test_div_non_contiguous_tensor():
    a = Tensor([2, 4, 6, 8, 10, 12], (2, 3))
    b = a[:, 1:]

    result = b / 2

    assert result.storage == [2.0, 3.0, 5.0, 6.0]


def test_add_different_shapes():
    a = Tensor([1, 2], (2,))
    b = Tensor([3, 4, 5], (3,))

    with pytest.raises(ValueError):
        a + b


def test_div_by_zero():
    a = Tensor([10, 20, 30], (3,))

    with pytest.raises(ZeroDivisionError):
        a / 0


def test_rdiv_by_zero():
    a = Tensor([0, 2, 5], (3,))

    with pytest.raises(ZeroDivisionError):
        10 / a


def test_add_does_not_modify_inputs():
    a = Tensor([1, 2, 3], (3,))
    b = Tensor([4, 5, 6], (3,))

    result = a + b

    assert a.storage == [1, 2, 3]
    assert b.storage == [4, 5, 6]
    assert result.storage is not a.storage
    assert result.storage is not b.storage

    a = Tensor([10, 20, 30], (3,))

    with pytest.raises(ZeroDivisionError):
        a / 0


def test_broadcast_add_matrix_vector():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = Tensor([10, 20, 30], (3,))

    result = a + b

    assert result.shape == (2, 3)
    assert result.storage == [11, 22, 33, 14, 25, 36]


def test_broadcast_add_column_vector():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = Tensor([10, 20], (2, 1))

    result = a + b

    assert result.shape == (2, 3)
    assert result.storage == [11, 12, 13, 24, 25, 26]


def test_broadcast_add_scalar():
    a = Tensor([1, 2, 3, 4], (2, 2))

    result = a + 10

    assert result.shape == (2, 2)
    assert result.storage == [11, 12, 13, 14]


def test_broadcast_incompatible_shapes():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = Tensor([10, 20], (2,))

    with pytest.raises(ValueError):
        a + b


def test_broadcast_add_non_contiguous_tensor():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    a = a.T

    b = Tensor([10, 20], (2,))

    result = a + b

    assert result.shape == (3, 2)
    assert result.storage == [11, 24, 12, 25, 13, 26]


def test_broadcast_add_two_non_contiguous_tensors():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3)).T
    b = Tensor([10, 20, 30, 40, 50, 60], (2, 3)).T

    result = a + b

    assert result.shape == (3, 2)
    assert result.storage == [11, 44, 22, 55, 33, 66]


def test_reverse_add_with_broadcasting():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = Tensor([10, 20, 30], (3,))

    result = a.__radd__(b)

    assert result.shape == (2, 3)
    assert result.storage == [11, 22, 33, 14, 25, 36]


def test_reverse_sub_with_broadcasting():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = Tensor([10, 20, 30], (3,))

    result = a.__rsub__(b)

    assert result.shape == (2, 3)
    assert result.storage == [9, 18, 27, 6, 15, 24]


def test_reverse_mul_with_broadcasting():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = Tensor([10, 20, 30], (3,))

    result = a.__rmul__(b)

    assert result.shape == (2, 3)
    assert result.storage == [10, 40, 90, 40, 100, 180]


def test_broadcast_scalar_tensor():
    a = Tensor([5], ())
    b = Tensor([1, 2, 3], (3,))

    result = a + b

    assert result.shape == (3,)
    assert result.storage == [6, 7, 8]


def test_broadcast_two_scalar_tensors():
    a = Tensor([5], ())
    b = Tensor([10], ())

    result = a + b

    assert result.shape == ()
    assert result.storage == [15]


def test_broadcast_scalar_tensor_with_matrix():
    a = Tensor([5], ())
    b = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = a + b

    assert result.shape == (2, 3)
    assert result.storage == [6, 7, 8, 9, 10, 11]


def test_broadcast_extra_leading_dimensions():
    a = Tensor([1, 2, 3], (3,))
    b = Tensor([10, 20, 30, 40, 50, 60], (2, 1, 3))

    result = a + b

    assert result.shape == (2, 1, 3)
    assert result.storage == [11, 22, 33, 41, 52, 63]


def test_broadcast_singleton_dimensions():
    a = Tensor([1, 2, 3], (1, 3))
    b = Tensor([10, 20], (2, 1))

    result = a + b

    assert result.shape == (2, 3)
    assert result.storage == [11, 12, 13, 21, 22, 23]


def test_broadcast_multiple_singleton_dimensions():
    a = Tensor([5], (1, 1, 1))
    b = Tensor([1, 2, 3, 4], (2, 2, 1))

    result = a + b

    assert result.shape == (2, 2, 1)
    assert result.storage == [6, 7, 8, 9]


def test_broadcast_zero_dimension_with_one():
    a = Tensor([], (0, 3))
    b = Tensor([1, 2, 3], (1, 3))

    result = a + b

    assert result.shape == (0, 3)
    assert result.storage == []


def test_broadcast_zero_dimension_with_vector():
    a = Tensor([], (0, 3))
    b = Tensor([10, 20, 30], (3,))

    result = a + b

    assert result.shape == (0, 3)
    assert result.storage == []


def test_broadcast_zero_dimension_incompatible():
    a = Tensor([], (0, 3))
    b = Tensor([1, 2], (2, 1))

    with pytest.raises(ValueError):
        a + b


def test_broadcast_subtraction():
    a = Tensor([10, 20, 30, 40, 50, 60], (2, 3))
    b = Tensor([1, 2, 3], (3,))

    result = a - b

    assert result.storage == [9, 18, 27, 39, 48, 57]


def test_broadcast_multiplication():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = Tensor([10, 20, 30], (3,))

    result = a * b

    assert result.storage == [10, 40, 90, 40, 100, 180]


def test_broadcast_division():
    a = Tensor([10, 20, 30, 40, 50, 60], (2, 3))
    b = Tensor([10, 10, 10], (3,))

    result = a / b

    assert result.storage == [1, 2, 3, 4, 5, 6]


def test_reverse_subtraction_with_scalar():
    a = Tensor([1, 2, 3], (3,))

    result = 10 - a

    assert result.storage == [9, 8, 7]


def test_reverse_division_with_scalar():
    a = Tensor([2, 4, 5], (3,))

    result = 20 / a

    assert result.storage == [10, 5, 4]


def test_broadcast_result_has_independent_storage():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = Tensor([10, 20, 30], (3,))

    result = a + b

    assert result.storage is not a.storage
    assert result.storage is not b.storage

    result[0, 0] = 999

    assert a.storage == [1, 2, 3, 4, 5, 6]
    assert b.storage == [10, 20, 30]