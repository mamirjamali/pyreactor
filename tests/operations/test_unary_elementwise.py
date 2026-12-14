from pyreactor.tensor import Tensor
from pyreactor.operations.unary_elementwise import unary_elementwise


def test_unary_elementwise():
    tensor = Tensor([1, 2, 3], (3,))

    result = unary_elementwise(
        tensor,
        lambda x: x * 2
    )

    assert result.shape == (3,)
    assert result.storage == [2, 4, 6]


def test_unary_elementwise_preserves_shape():
    tensor = Tensor(
        [1, 2, 3, 4, 5, 6],
        (2, 3)
    )

    result = unary_elementwise(
        tensor,
        lambda x: x + 10
    )

    assert result.shape == (2, 3)
    assert result.storage == [11, 12, 13, 14, 15, 16]


def test_unary_elementwise_non_contiguous():
    tensor = Tensor(
        [1, 2, 3, 4],
        (2, 2)
    ).T

    result = unary_elementwise(
        tensor,
        lambda x: x * 2
    )

    assert result.shape == (2, 2)
    assert result.storage == [2, 6, 4, 8]


def test_unary_elementwise_scalar():
    tensor = Tensor([5], ())

    result = unary_elementwise(
        tensor,
        lambda x: x * 3
    )

    assert result.shape == ()
    assert result.storage == [15]


def test_unary_elementwise_empty_tensor():
    tensor = Tensor([], (0, 3))

    result = unary_elementwise(
        tensor,
        lambda x: x * 2
    )

    assert result.shape == (0, 3)
    assert result.storage == []


def test_unary_elementwise_does_not_modify_input():
    tensor = Tensor([1, 2, 3], (3,))

    result = unary_elementwise(
        tensor,
        lambda x: x * 2
    )

    assert tensor.storage == [1, 2, 3]
    assert result.storage == [2, 4, 6]
    assert result.storage is not tensor.storage