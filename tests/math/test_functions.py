
import math

import pytest

from pyreactor.tensor import Tensor
from pyreactor.math import sqrt, exp, log, sin, cos, tan

from pyreactor.helper.iteration import iter_coordinates


def tensor_values(tensor):
    return [
        tensor._get_integer_indexed(coord)
        for coord in iter_coordinates(tensor.shape)
    ]

def test_sqrt():
    tensor = Tensor([1, 4, 9, 16], (4,))

    result = sqrt(tensor)

    assert result.shape == (4,)
    assert tensor_values(result) == [1.0, 2.0, 3.0, 4.0]


def test_exp():
    tensor = Tensor([0, 1, 2], (3,))

    result = exp(tensor)

    assert result.shape == (3,)
    assert tensor_values(result) == pytest.approx(
        [1.0, math.e, math.e ** 2]
    )


def test_log():
    tensor = Tensor([1, math.e, math.e ** 2], (3,))

    result = log(tensor)

    assert result.shape == (3,)
    assert tensor_values(result) == pytest.approx([0.0, 1.0, 2.0])


def test_math_functions_support_non_contiguous_views():
    tensor = Tensor([1, 100, 4, 200, 9, 300], (2, 3))
    view = tensor[:, ::2]

    result = sqrt(view)

    assert result.shape == (2, 2)
    assert tensor_values(result) == pytest.approx([
        1.0,
        2.0,
        math.sqrt(200),
        math.sqrt(300)
    ])


def test_math_functions_do_not_modify_input():
    tensor = Tensor([1, 4, 9], (3,))
    original = tensor_values(tensor)

    result = sqrt(tensor)

    assert tensor_values(tensor) == original
    assert result is not tensor


def test_sqrt_negative_value_raises_value_error():
    tensor = Tensor([-1, 4], (2,))

    with pytest.raises(ValueError):
        sqrt(tensor)


def test_log_zero_raises_value_error():
    tensor = Tensor([1, 0], (2,))

    with pytest.raises(ValueError):
        log(tensor)


def test_log_negative_value_raises_value_error():
    tensor = Tensor([-1, 2], (2,))

    with pytest.raises(ValueError):
        log(tensor)


def test_sin():
    tensor = Tensor([0, math.pi / 2, math.pi], (3,))

    result = sin(tensor)

    assert result.shape == (3,)
    assert tensor_values(result) == pytest.approx(
        [0.0, 1.0, 0.0],
        abs=1e-12
    )


def test_cos():
    tensor = Tensor([0, math.pi / 2, math.pi], (3,))

    result = cos(tensor)

    assert result.shape == (3,)
    assert tensor_values(result) == pytest.approx(
        [1.0, 0.0, -1.0],
        abs=1e-12
    )


def test_tan():
    tensor = Tensor([0, math.pi / 4], (2,))

    result = tan(tensor)

    assert result.shape == (2,)
    assert tensor_values(result) == pytest.approx([0.0, 1.0])


def test_trigonometric_identity():
    tensor = Tensor([0, 0.5, 1.0, 2.0], (4,))

    result = sin(tensor) ** 2 + cos(tensor) ** 2

    assert tensor_values(result) == pytest.approx([1.0] * 4)


def test_math_functions_with_scalar_tensor():
    tensor = Tensor([4], ())

    assert tensor_values(sqrt(tensor)) == pytest.approx([2])
    assert tensor_values(exp(tensor)) == pytest.approx([math.exp(4)])
    assert tensor_values(log(tensor)) == pytest.approx([math.log(4)])


def test_math_functions_with_empty_tensor():
    tensor = Tensor([], (0,))

    assert tensor_values(sqrt(tensor)) == []
    assert tensor_values(exp(tensor)) == []
    assert tensor_values(log(tensor)) == []
    assert tensor_values(sin(tensor)) == []
    assert tensor_values(cos(tensor)) == []
    assert tensor_values(tan(tensor)) == []


@pytest.mark.parametrize(
    "operation, reference",
    [
        (sqrt, math.sqrt),
        (exp, math.exp),
        (log, math.log),
        (sin, math.sin),
        (cos, math.cos),
        (tan, math.tan),
    ],
)
def test_math_functions_support_non_contiguous_views(operation, reference):
    tensor = Tensor([1.0, 2.0, 3.0, 4.0], (4,))
    view = tensor[::2]

    result = operation(view)

    expected = [reference(1.0), reference(3.0)]

    assert result.shape == (2,)
    assert tensor_values(result) == pytest.approx(expected)


def test_exp_overflow_raises_overflow_error():
    tensor = Tensor([1000.0], (1,))

    with pytest.raises(OverflowError):
        exp(tensor)


def test_exp_overflow_does_not_modify_input():
    tensor = Tensor([1.0, 1000.0], (2,))

    original = tensor_values(tensor)

    with pytest.raises(OverflowError):
        exp(tensor)

    assert tensor_values(tensor) == original