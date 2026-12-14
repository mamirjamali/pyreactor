
import pytest

from pyreactor.tensor import Tensor
from pyreactor.helper.iteration import iter_coordinates


def tensor_values(tensor):
    return [
        tensor._get_integer_indexed(coord)
        for coord in iter_coordinates(tensor.shape)
    ]


def test_power_with_scalar():
    tensor = Tensor([2, 3, 4], (3,))

    result = tensor ** 2

    assert result.shape == (3,)
    assert tensor_values(result) == [4, 9, 16]


def test_power_with_zero():
    tensor = Tensor([2, 3, 4], (3,))

    result = tensor ** 0

    assert tensor_values(result) == [1, 1, 1]


def test_power_with_negative_exponent():
    tensor = Tensor([2, 4, 5], (3,))

    result = tensor ** -1

    assert tensor_values(result) == pytest.approx([
        0.5, 0.25, 0.2
    ])


def test_power_with_tensor():
    base = Tensor([2, 3, 4], (3,))
    exponent = Tensor([2, 3, 2], (3,))

    result = base ** exponent

    assert result.shape == (3,)
    assert tensor_values(result) == [4, 27, 16]


def test_power_with_broadcasting():
    base = Tensor([2, 3], (2, 1))
    exponent = Tensor([1, 2, 3], (1, 3))

    result = base ** exponent

    assert result.shape == (2, 3)
    assert tensor_values(result) == [
        2, 4, 8,
        3, 9, 27
    ]


def test_builtin_pow():
    tensor = Tensor([2, 3, 4], (3,))

    result = pow(tensor, 2)

    assert tensor_values(result) == [4, 9, 16]


def test_power_does_not_modify_input():
    tensor = Tensor([2, 3, 4], (3,))

    result = tensor ** 2

    assert tensor_values(tensor) == [2, 3, 4]
    assert result is not tensor



def test_power_with_scalar_base():
    exponent = Tensor([1, 2, 3], (3,))

    result = 2 ** exponent

    assert result.shape == (3,)
    assert tensor_values(result) == [2, 4, 8]


def test_math_pow_function():
    from pyreactor.math import pow as tensor_pow

    tensor = Tensor([2, 3, 4], (3,))

    result = tensor_pow(tensor, 2)

    assert tensor_values(result) == [4, 9, 16]


def test_power_zero_to_zero():
    tensor = Tensor([0], (1,))

    result = tensor ** 0

    assert tensor_values(result) == [1]


def test_power_negative_base_fractional_exponent():
    tensor = Tensor([-1.0], (1,))

    result = tensor ** 0.5

    assert isinstance(tensor_values(result)[0], complex)


def test_power_zero_to_negative_exponent_raises():
    tensor = Tensor([0.0], (1,))

    with pytest.raises(ZeroDivisionError):
        tensor ** -1


def test_power_with_incompatible_shapes_raises():
    base = Tensor([2, 3], (2,))
    exponent = Tensor([1, 2, 3], (3,))

    with pytest.raises(ValueError):
        base ** exponent