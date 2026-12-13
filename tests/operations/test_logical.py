import pytest

from pyreactor.tensor import Tensor


def test_logical_and():
    a = Tensor([True, False, True], (3,))
    b = Tensor([True, True, False], (3,))

    result = a & b

    assert result.shape == (3,)
    assert result.storage == [True, False, False]


def test_logical_or():
    a = Tensor([True, False, True], (3,))
    b = Tensor([False, False, True], (3,))

    result = a | b

    assert result.storage == [True, False, True]


def test_logical_not():
    a = Tensor([True, False, True], (3,))

    result = ~a

    assert result.storage == [False, True, False]


def test_logical_operations_accept_boolean_scalars():
    tensor = Tensor([True, False], (2,))

    assert (tensor & True).storage == [True, False]
    assert (False | tensor).storage == [True, False]


def test_logical_and_broadcasting():
    a = Tensor(
        [True, False, True, False, True, False],
        (2, 3)
    )

    b = Tensor([True, False, True], (3,))

    result = a & b

    assert result.shape == (2, 3)
    assert result.storage == [
        True, False, True,
        False, False, False
    ]


def test_logical_operations_return_boolean_values():
    a = Tensor([True, False], (2,))
    b = Tensor([False, True], (2,))

    results = [
        a & b,
        a | b,
        ~a,
    ]

    for result in results:
        assert all(
            isinstance(value, bool)
            for value in result.storage
        )


@pytest.mark.parametrize(
    "operation",
    [
        lambda a, b: a & b,
        lambda a, b: a | b,
    ]
)
def test_logical_binary_operations_reject_numeric_values(operation):
    a = Tensor([1, 0], (2,))
    b = Tensor([True, False], (2,))

    with pytest.raises(TypeError):
        operation(a, b)


def test_logical_not_rejects_numeric_values():
    a = Tensor([1, 0], (2,))

    with pytest.raises(TypeError):
        ~a


def test_logical_and_incompatible_shapes():
    a = Tensor([True, False], (2,))
    b = Tensor([True, False, True], (3,))

    with pytest.raises(ValueError):
        a & b
