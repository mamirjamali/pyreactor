
import pytest
import operator


from pyreactor.tensor import Tensor
from pyreactor.math import (
    sum as tensor_sum,
    mean as tensor_mean,
    prod as tensor_prod,
    min as tensor_min,
    max as tensor_max,
)
from pyreactor.helper.iteration import iter_coordinates
from pyreactor.helper.reduction import iter_reduction_coordinates, reduce_tensor, _NO_INITIAL


def tensor_values(tensor):
    return [
        tensor._get_integer_indexed(coord)
        for coord in iter_coordinates(tensor.shape)
    ]


def test_sum_all_elements():
    tensor = Tensor([1, 2, 3, 4], (4,))

    result = tensor_sum(tensor)

    assert result.shape == ()
    assert tensor_values(result) == [10]



def test_sum_scalar_tensor():
    tensor = Tensor([7], ())

    result = tensor_sum(tensor)

    assert result.shape == ()
    assert tensor_values(result) == [7]


def test_sum_empty_tensor():
    tensor = Tensor([], (0,))

    result = tensor_sum(tensor)

    assert result.shape == ()
    assert tensor_values(result) == [0]


def test_sum_non_contiguous_view():
    tensor = Tensor([1, 2, 3, 4], (4,))
    view = tensor[::2]

    result = tensor_sum(view)

    assert result.shape == ()
    assert tensor_values(result) == [4]


def test_sum_does_not_modify_input():
    tensor = Tensor([1, 2, 3, 4], (4,))
    original_storage = tensor.storage.copy()

    result = tensor_sum(tensor)

    assert tensor.storage == original_storage
    assert result.storage is not tensor.storage


def test_sum_along_axis_0():
    tensor = Tensor(
        [1, 2, 3, 4, 5, 6],
        (2, 3)
    )

    result = tensor_sum(tensor, axis=0)

    assert result.shape == (3,)
    assert tensor_values(result) == [5, 7, 9]


def test_sum_along_axis_1():
    tensor = Tensor(
        [1, 2, 3, 4, 5, 6],
        (2, 3)
    )

    result = tensor_sum(tensor, axis=1)

    assert result.shape == (2,)
    assert tensor_values(result) == [6, 15]


# --------------------------------------------------
# Negative axis
# --------------------------------------------------

def test_sum_with_negative_axis_minus_1():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_sum(tensor, axis=-1)

    assert result.shape == (2,)
    assert tensor_values(result) == [6, 15]


def test_sum_with_negative_axis_minus_2():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_sum(tensor, axis=-2)

    assert result.shape == (3,)
    assert tensor_values(result) == [5, 7, 9]


# --------------------------------------------------
# Invalid axis
# --------------------------------------------------

def test_sum_axis_out_of_range():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    with pytest.raises(ValueError):
        tensor_sum(tensor, axis=2)


def test_sum_axis_too_negative():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    with pytest.raises(ValueError):
        tensor_sum(tensor, axis=-3)


# --------------------------------------------------
# 3D Tensor
# --------------------------------------------------

def test_sum_3d_axis_0():
    tensor = Tensor(list(range(1, 13)), (2, 2, 3))

    result = tensor_sum(tensor, axis=0)

    assert result.shape == (2, 3)
    assert tensor_values(result) == [8, 10, 12, 14, 16, 18]


def test_sum_3d_axis_1():
    tensor = Tensor(list(range(1, 13)), (2, 2, 3))

    result = tensor_sum(tensor, axis=1)

    assert result.shape == (2, 3)
    assert tensor_values(result) == [5, 7, 9, 17, 19, 21]


def test_sum_3d_axis_2():
    tensor = Tensor(list(range(1, 13)), (2, 2, 3))

    result = tensor_sum(tensor, axis=2)

    assert result.shape == (2, 2)
    assert tensor_values(result) == [6, 15, 24, 33]


# --------------------------------------------------
# Non-contiguous view with axis
# --------------------------------------------------

def test_sum_non_contiguous_view_along_axis():
    tensor = Tensor(list(range(1, 13)), (3, 4))
    view = tensor[:, ::2]

    result = tensor_sum(view, axis=0)

    assert result.shape == (2,)
    assert tensor_values(result) == [15, 21]


def test_sum_non_contiguous_view_along_last_axis():
    tensor = Tensor(list(range(1, 13)), (3, 4))
    view = tensor[:, ::2]

    result = tensor_sum(view, axis=1)

    assert result.shape == (3,)
    assert tensor_values(result) == [4, 12, 20]


# --------------------------------------------------
# Empty dimensions
# --------------------------------------------------

def test_sum_empty_reduced_dimension():
    tensor = Tensor([], (2, 0, 3))

    result = tensor_sum(tensor, axis=1)

    assert result.shape == (2, 3)
    assert tensor_values(result) == [0, 0, 0, 0, 0, 0]


def test_sum_empty_output_dimension():
    tensor = Tensor([], (2, 0, 3))

    result = tensor_sum(tensor, axis=0)

    assert result.shape == (0, 3)
    assert tensor_values(result) == []


# --------------------------------------------------
# Single-element dimension
# --------------------------------------------------

def test_sum_single_element_reduced_dimension():
    tensor = Tensor([1, 2, 3], (1, 3))

    result = tensor_sum(tensor, axis=0)

    assert result.shape == (3,)
    assert tensor_values(result) == [1, 2, 3]


# --------------------------------------------------
# Output storage independence
# --------------------------------------------------

def test_sum_axis_result_has_independent_storage():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_sum(tensor, axis=0)

    assert result.storage is not tensor.storage


# --------------------------------------------------
# Keepdims
# --------------------------------------------------

def test_sum_keepdims_axis_0():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_sum(tensor, axis=0, keepdims=True)

    assert result.shape == (1, 3)
    assert tensor_values(result) == [5, 7, 9]


def test_sum_keepdims_axis_1():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_sum(tensor, axis=1, keepdims=True)

    assert result.shape == (2, 1)
    assert tensor_values(result) == [6, 15]


def test_sum_keepdims_negative_axis():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_sum(tensor, axis=-1, keepdims=True)

    assert result.shape == (2, 1)
    assert tensor_values(result) == [6, 15]


def test_sum_keepdims_3d_tensor():
    tensor = Tensor(list(range(1, 13)), (2, 2, 3))

    result = tensor_sum(tensor, axis=1, keepdims=True)

    assert result.shape == (2, 1, 3)
    assert tensor_values(result) == [5, 7, 9, 17, 19, 21]


def test_sum_keepdims_all_elements():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_sum(tensor, keepdims=True)

    assert result.shape == (1, 1)
    assert tensor_values(result) == [21]


def test_sum_keepdims_false_preserves_existing_behavior():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_sum(tensor, axis=1, keepdims=False)

    assert result.shape == (2,)
    assert tensor_values(result) == [6, 15]


# --------------------------------------------------
# Mean - Basic
# --------------------------------------------------

def test_mean_all_elements():
    tensor = Tensor([2, 4, 6, 8], (4,))

    result = tensor_mean(tensor)

    assert result.shape == ()
    assert tensor_values(result) == [5.0]


def test_mean_scalar_tensor():
    tensor = Tensor([7], ())

    result = tensor_mean(tensor)

    assert result.shape == ()
    assert tensor_values(result) == [7.0]


def test_mean_does_not_modify_input():
    tensor = Tensor([2, 4, 6, 8], (4,))
    original_storage = tensor.storage.copy()

    result = tensor_mean(tensor)

    assert tensor.storage == original_storage
    assert result.storage is not tensor.storage


# --------------------------------------------------
# Mean - Axis
# --------------------------------------------------

def test_mean_along_axis_0():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_mean(tensor, axis=0)

    assert result.shape == (3,)
    assert tensor_values(result) == [2.5, 3.5, 4.5]


def test_mean_along_axis_1():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_mean(tensor, axis=1)

    assert result.shape == (2,)
    assert tensor_values(result) == [2.0, 5.0]


def test_mean_with_negative_axis():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_mean(tensor, axis=-1)

    assert result.shape == (2,)
    assert tensor_values(result) == [2.0, 5.0]


# --------------------------------------------------
# Mean - Keepdims
# --------------------------------------------------

def test_mean_keepdims_axis_0():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_mean(tensor, axis=0, keepdims=True)

    assert result.shape == (1, 3)
    assert tensor_values(result) == [2.5, 3.5, 4.5]


def test_mean_keepdims_axis_1():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_mean(tensor, axis=1, keepdims=True)

    assert result.shape == (2, 1)
    assert tensor_values(result) == [2.0, 5.0]


def test_mean_keepdims_all_elements():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_mean(tensor, keepdims=True)

    assert result.shape == (1, 1)
    assert tensor_values(result) == [3.5]


# --------------------------------------------------
# Mean - Higher Dimensions
# --------------------------------------------------

def test_mean_3d_axis_1():
    tensor = Tensor(list(range(1, 9)), (2, 2, 2))

    result = tensor_mean(tensor, axis=1)

    assert result.shape == (2, 2)
    assert tensor_values(result) == [2.0, 3.0, 6.0, 7.0]


# --------------------------------------------------
# Mean - Non-contiguous View
# --------------------------------------------------

def test_mean_non_contiguous_view():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    view = tensor[:, ::2]

    result = tensor_mean(view, axis=1)

    assert result.shape == (2,)
    assert tensor_values(result) == [2.0, 5.0]


# --------------------------------------------------
# Mean - Empty Tensor
# --------------------------------------------------

def test_mean_empty_tensor_raises_error():
    tensor = Tensor([], (0,))

    with pytest.raises(ValueError):
        tensor_mean(tensor)


def test_mean_empty_reduced_dimension_raises_error():
    tensor = Tensor([], (2, 0, 3))

    with pytest.raises(ValueError):
        tensor_mean(tensor, axis=1)



# --------------------------------------------------
# Product - Basic
# --------------------------------------------------

def test_prod_all_elements():
    tensor = Tensor([2, 3, 4], (3,))

    result = tensor_prod(tensor)

    assert result.shape == ()
    assert tensor_values(result) == [24]


def test_prod_scalar_tensor():
    tensor = Tensor([7], ())

    result = tensor_prod(tensor)

    assert result.shape == ()
    assert tensor_values(result) == [7]


def test_prod_empty_tensor():
    tensor = Tensor([], (0,))

    result = tensor_prod(tensor)

    assert result.shape == ()
    assert tensor_values(result) == [1]


def test_prod_does_not_modify_input():
    tensor = Tensor([2, 3, 4], (3,))
    original_storage = tensor.storage.copy()

    result = tensor_prod(tensor)

    assert tensor.storage == original_storage
    assert result.storage is not tensor.storage


# --------------------------------------------------
# Product - Axis
# --------------------------------------------------

def test_prod_along_axis_0():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_prod(tensor, axis=0)

    assert result.shape == (3,)
    assert tensor_values(result) == [4, 10, 18]


def test_prod_along_axis_1():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_prod(tensor, axis=1)

    assert result.shape == (2,)
    assert tensor_values(result) == [6, 120]


def test_prod_with_negative_axis():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_prod(tensor, axis=-1)

    assert result.shape == (2,)
    assert tensor_values(result) == [6, 120]


# --------------------------------------------------
# Product - Keepdims
# --------------------------------------------------

def test_prod_keepdims_axis_0():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_prod(tensor, axis=0, keepdims=True)

    assert result.shape == (1, 3)
    assert tensor_values(result) == [4, 10, 18]


def test_prod_keepdims_axis_1():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_prod(tensor, axis=1, keepdims=True)

    assert result.shape == (2, 1)
    assert tensor_values(result) == [6, 120]


def test_prod_keepdims_all_elements():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = tensor_prod(tensor, keepdims=True)

    assert result.shape == (1, 1)
    assert tensor_values(result) == [720]


# --------------------------------------------------
# Product - Higher Dimensions
# --------------------------------------------------

def test_prod_3d_axis_1():
    tensor = Tensor(list(range(1, 9)), (2, 2, 2))

    result = tensor_prod(tensor, axis=1)

    assert result.shape == (2, 2)
    assert tensor_values(result) == [3, 8, 35, 48]


# --------------------------------------------------
# Product - Non-contiguous Views
# --------------------------------------------------

def test_prod_non_contiguous_view():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    view = tensor[:, ::2]

    result = tensor_prod(view, axis=1)

    assert result.shape == (2,)
    assert tensor_values(result) == [3, 24]


# --------------------------------------------------
# Product - Empty Dimensions
# --------------------------------------------------

def test_prod_empty_reduced_dimension():
    tensor = Tensor([], (2, 0, 3))

    result = tensor_prod(tensor, axis=1)

    assert result.shape == (2, 3)
    assert tensor_values(result) == [1, 1, 1, 1, 1, 1]


def test_prod_empty_output_dimension():
    tensor = Tensor([], (0, 3))

    result = tensor_prod(tensor, axis=1)

    assert result.shape == (0,)
    assert tensor_values(result) == []


# --------------------------------------------------
# Minimum - Basic
# --------------------------------------------------

def test_min_all_elements():
    tensor = Tensor([8, 3, 9, 2, 5], (5,))

    result = tensor_min(tensor)

    assert result.shape == ()
    assert tensor_values(result) == [2]


def test_min_scalar_tensor():
    tensor = Tensor([7], ())

    result = tensor_min(tensor)

    assert result.shape == ()
    assert tensor_values(result) == [7]


def test_min_does_not_modify_input():
    tensor = Tensor([8, 3, 9, 2, 5], (5,))
    original_storage = tensor.storage.copy()

    result = tensor_min(tensor)

    assert tensor.storage == original_storage
    assert result.storage is not tensor.storage


# --------------------------------------------------
# Minimum - Axis
# --------------------------------------------------

def test_min_along_axis_0():
    tensor = Tensor([8, 3, 9, 2, 5, 6], (2, 3))

    result = tensor_min(tensor, axis=0)

    assert result.shape == (3,)
    assert tensor_values(result) == [2, 3, 6]


def test_min_along_axis_1():
    tensor = Tensor([8, 3, 9, 2, 5, 6], (2, 3))

    result = tensor_min(tensor, axis=1)

    assert result.shape == (2,)
    assert tensor_values(result) == [3, 2]


def test_min_with_negative_axis():
    tensor = Tensor([8, 3, 9, 2, 5, 6], (2, 3))

    result = tensor_min(tensor, axis=-1)

    assert result.shape == (2,)
    assert tensor_values(result) == [3, 2]


# --------------------------------------------------
# Minimum - Keepdims
# --------------------------------------------------

def test_min_keepdims_axis_0():
    tensor = Tensor([8, 3, 9, 2, 5, 6], (2, 3))

    result = tensor_min(tensor, axis=0, keepdims=True)

    assert result.shape == (1, 3)
    assert tensor_values(result) == [2, 3, 6]


def test_min_keepdims_axis_1():
    tensor = Tensor([8, 3, 9, 2, 5, 6], (2, 3))

    result = tensor_min(tensor, axis=1, keepdims=True)

    assert result.shape == (2, 1)
    assert tensor_values(result) == [3, 2]


def test_min_keepdims_all_elements():
    tensor = Tensor([8, 3, 9, 2, 5, 6], (2, 3))

    result = tensor_min(tensor, keepdims=True)

    assert result.shape == (1, 1)
    assert tensor_values(result) == [2]


# --------------------------------------------------
# Minimum - Higher Dimensions
# --------------------------------------------------

def test_min_3d_axis_1():
    tensor = Tensor(list(range(1, 9)), (2, 2, 2))

    result = tensor_min(tensor, axis=1)

    assert result.shape == (2, 2)
    assert tensor_values(result) == [1, 2, 5, 6]


# --------------------------------------------------
# Minimum - Non-contiguous Views
# --------------------------------------------------

def test_min_non_contiguous_view():
    tensor = Tensor([8, 3, 9, 2, 5, 6], (2, 3))
    view = tensor[:, ::2]

    result = tensor_min(view, axis=1)

    assert result.shape == (2,)
    assert tensor_values(result) == [8, 2]


# --------------------------------------------------
# Minimum - Empty Dimensions
# --------------------------------------------------

def test_min_empty_tensor_raises_error():
    tensor = Tensor([], (0,))

    with pytest.raises(ValueError):
        tensor_min(tensor)


def test_min_empty_reduced_dimension_raises_error():
    tensor = Tensor([], (2, 0, 3))

    with pytest.raises(ValueError):
        tensor_min(tensor, axis=1)

# --------------------------------------------------
# Maximum - Basic
# --------------------------------------------------

def test_max_all_elements():
    tensor = Tensor([8, 3, 9, 2, 5], (5,))

    result = tensor_max(tensor)

    assert result.shape == ()
    assert tensor_values(result) == [9]


def test_max_scalar_tensor():
    tensor = Tensor([7], ())

    result = tensor_max(tensor)

    assert result.shape == ()
    assert tensor_values(result) == [7]


def test_max_does_not_modify_input():
    tensor = Tensor([8, 3, 9, 2, 5], (5,))
    original_storage = tensor.storage.copy()

    result = tensor_max(tensor)

    assert tensor.storage == original_storage
    assert result.storage is not tensor.storage


# --------------------------------------------------
# Maximum - Axis
# --------------------------------------------------

def test_max_along_axis_0():
    tensor = Tensor([8, 3, 9, 2, 5, 6], (2, 3))

    result = tensor_max(tensor, axis=0)

    assert result.shape == (3,)
    assert tensor_values(result) == [8, 5, 9]


def test_max_along_axis_1():
    tensor = Tensor([8, 3, 9, 2, 5, 6], (2, 3))

    result = tensor_max(tensor, axis=1)

    assert result.shape == (2,)
    assert tensor_values(result) == [9, 6]


def test_max_with_negative_axis():
    tensor = Tensor([8, 3, 9, 2, 5, 6], (2, 3))

    result = tensor_max(tensor, axis=-1)

    assert result.shape == (2,)
    assert tensor_values(result) == [9, 6]


# --------------------------------------------------
# Maximum - Keepdims
# --------------------------------------------------

def test_max_keepdims_axis_0():
    tensor = Tensor([8, 3, 9, 2, 5, 6], (2, 3))

    result = tensor_max(tensor, axis=0, keepdims=True)

    assert result.shape == (1, 3)
    assert tensor_values(result) == [8, 5, 9]


def test_max_keepdims_axis_1():
    tensor = Tensor([8, 3, 9, 2, 5, 6], (2, 3))

    result = tensor_max(tensor, axis=1, keepdims=True)

    assert result.shape == (2, 1)
    assert tensor_values(result) == [9, 6]


def test_max_keepdims_all_elements():
    tensor = Tensor([8, 3, 9, 2, 5, 6], (2, 3))

    result = tensor_max(tensor, keepdims=True)

    assert result.shape == (1, 1)
    assert tensor_values(result) == [9]


# --------------------------------------------------
# Maximum - Higher Dimensions
# --------------------------------------------------

def test_max_3d_axis_1():
    tensor = Tensor(list(range(1, 9)), (2, 2, 2))

    result = tensor_max(tensor, axis=1)

    assert result.shape == (2, 2)
    assert tensor_values(result) == [3, 4, 7, 8]


# --------------------------------------------------
# Maximum - Non-contiguous Views
# --------------------------------------------------

def test_max_non_contiguous_view():
    tensor = Tensor([8, 3, 9, 2, 5, 6], (2, 3))
    view = tensor[:, ::2]

    result = tensor_max(view, axis=1)

    assert result.shape == (2,)
    assert tensor_values(result) == [9, 6]


# --------------------------------------------------
# Maximum - Empty Dimensions
# --------------------------------------------------

def test_max_empty_tensor_raises_error():
    tensor = Tensor([], (0,))

    with pytest.raises(ValueError):
        tensor_max(tensor)


def test_max_empty_reduced_dimension_raises_error():
    tensor = Tensor([], (2, 0, 3))

    with pytest.raises(ValueError):
        tensor_max(tensor, axis=1)


def test_iter_reduction_coordinates_axis_1():
    result = list(
        iter_reduction_coordinates(
            shape=(2, 3),
            axis=1,
            keepdims=False,
        )
    )

    assert result == [
        ((0,), [(0, 0), (0, 1), (0, 2)]),
        ((1,), [(1, 0), (1, 1), (1, 2)]),
    ]


def test_iter_reduction_coordinates_keepdims():
    result = list(
        iter_reduction_coordinates(
            shape=(2, 3),
            axis=1,
            keepdims=True,
        )
    )

    assert result == [
        ((0, 0), [(0, 0), (0, 1), (0, 2)]),
        ((1, 0), [(1, 0), (1, 1), (1, 2)]),
    ]


def test_iter_reduction_coordinates_axis_0():
    result = list(
        iter_reduction_coordinates(
            shape=(2, 3),
            axis=0,
            keepdims=False,
        )
    )

    assert result == [
        ((0,), [(0, 0), (1, 0)]),
        ((1,), [(0, 1), (1, 1)]),
        ((2,), [(0, 2), (1, 2)]),
    ]


def test_reduce_tensor_sum():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = reduce_tensor(
        tensor,
        operation=operator.add,
        initial=0,
        axis=1,
    )

    assert result.shape == (2,)
    assert result.storage == [6, 15]


def test_reduce_tensor_product():
    tensor = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = reduce_tensor(
        tensor,
        operation=operator.mul,
        initial=1,
        axis=1,
    )

    assert result.shape == (2,)
    assert result.storage == [6, 120]


def test_reduce_tensor_minimum():
    tensor = Tensor([-8, -3, -9, 2, 5, 6], (2, 3))

    result = reduce_tensor(
        tensor,
        operation=lambda a, b: a if a < b else b,
        initial=_NO_INITIAL,
        axis=1,
    )

    assert result.shape == (2,)
    assert result.storage == [-9, 2]