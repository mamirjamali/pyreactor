import pytest

from pyreactor.operations.elementwise import elementwise
from pyreactor.tensor import Tensor


def test_elementwise_applies_operation_to_broadcast_tensors():
    left = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    right = Tensor([10, 20, 30], (3,))

    result = elementwise(left, right, lambda a, b: a + b)

    assert result.shape == (2, 3)
    assert result.storage == [11, 22, 33, 14, 25, 36]


def test_elementwise_applies_operation_to_scalar():
    tensor = Tensor([1, 2, 3], (3,))

    result = elementwise(tensor, 10, lambda a, b: a * b)

    assert result.storage == [10, 20, 30]


def test_elementwise_rejects_unsupported_operand():
    tensor = Tensor([1, 2, 3], (3,))

    with pytest.raises(TypeError, match="Operand must be a Tensor or a numeric scalar"):
        elementwise(tensor, object(), lambda a, b: a + b)
