
from pyreactor.tensor import Tensor
from pyreactor.math import sum as tensor_sum

from pyreactor.helper.iteration import iter_coordinates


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
