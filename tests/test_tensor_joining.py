import pytest

from pyreactor.tensor import Tensor, chunk, concatenate, split, stack

def test_concatenate_dim_0():
    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([5, 6, 7, 8], (2, 2))

    result = concatenate((a, b), dim=0)

    assert result.shape == (4, 2)
    assert result.storage == [
        1, 2,
        3, 4,
        5, 6,
        7, 8
    ]


def test_concatenate_dim_1():
    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([5, 6, 7, 8], (2, 2))

    result = concatenate((a, b), dim=1)

    assert result.shape == (2, 4)
    assert result.storage == [
        1, 2, 5, 6,
        3, 4, 7, 8
    ]


def test_concatenate_3d():
    a = Tensor(list(range(1, 13)), (2, 2, 3))
    b = Tensor(list(range(13, 25)), (2, 2, 3))

    result = concatenate((a, b), dim=1)

    assert result.shape == (2, 4, 3)
    assert result.storage == [
        1, 2, 3,
        4, 5, 6,
        13, 14, 15,
        16, 17, 18,
        7, 8, 9,
        10, 11, 12,
        19, 20, 21,
        22, 23, 24
    ]


def test_concatenate_multiple_tensors():
    a = Tensor([1, 2], (1, 2))
    b = Tensor([3, 4], (1, 2))
    c = Tensor([5, 6], (1, 2))

    result = concatenate((a, b, c), dim=0)

    assert result.shape == (3, 2)
    assert result.storage == [1, 2, 3, 4, 5, 6]


def test_concatenate_negative_dim():
    a = Tensor([1, 2], (2,))
    b = Tensor([3, 4], (2,))

    result = concatenate((a, b), dim=-1)

    assert result.shape == (4,)
    assert result.storage == [1, 2, 3, 4]


def test_concatenate_non_contiguous():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    b = Tensor([7, 8, 9, 10, 11, 12], (2, 3))

    a = a.transpose(0, 1)

    result = concatenate((a, b.transpose(0, 1)), dim=1)

    assert result.shape == (3, 4)

    assert result.storage == [
        1, 4, 7, 10,
        2, 5, 8, 11,
        3, 6, 9, 12
    ]


def test_concatenate_independent_storage():
    a = Tensor([1, 2], (2,))
    b = Tensor([3, 4], (2,))

    result = concatenate((a, b))

    assert result.storage is not a.storage
    assert result.storage is not b.storage


def test_concatenate_invalid_dimensions():
    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([5, 6, 7, 8], (2, 2))

    with pytest.raises(IndexError):
        concatenate((a, b), dim=2)


def test_concatenate_different_ndim():
    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([5, 6], (2,))

    with pytest.raises(ValueError):
        concatenate((a, b), dim=0)


def test_concatenate_incompatible_shapes():
    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([5, 6, 7, 8, 9, 10], (3, 2))

    with pytest.raises(ValueError):
        concatenate((a, b), dim=1)


def test_concatenate_empty_input():
    with pytest.raises(ValueError):
        concatenate(())


def test_stack_dim_0():
    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([5, 6, 7, 8], (2, 2))

    result = stack((a, b), dim=0)

    assert result.shape == (2, 2, 2)
    assert result.storage == [
        1, 2, 3, 4,
        5, 6, 7, 8
    ]


def test_stack_dim_1():
    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([5, 6, 7, 8], (2, 2))

    result = stack((a, b), dim=1)

    assert result.shape == (2, 2, 2)
    assert result.storage == [
        1, 2, 5, 6,
        3, 4, 7, 8
    ]


def test_stack_dim_2():
    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([5, 6, 7, 8], (2, 2))

    result = stack((a, b), dim=2)

    assert result.shape == (2, 2, 2)
    assert result.storage == [
        1, 5, 2, 6,
        3, 7, 4, 8
    ]


def test_stack_multiple_tensors():
    a = Tensor([1, 2], (1, 2))
    b = Tensor([3, 4], (1, 2))
    c = Tensor([5, 6], (1, 2))

    result = stack((a, b, c), dim=0)

    assert result.shape == (3, 1, 2)
    assert result.storage == [1, 2, 3, 4, 5, 6]


def test_stack_negative_dim():
    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([5, 6, 7, 8], (2, 2))

    result = stack((a, b), dim=-1)

    assert result.shape == (2, 2, 2)


def test_stack_different_shapes():
    a = Tensor([1, 2, 3, 4], (2, 2))
    b = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    with pytest.raises(ValueError):
        stack((a, b))


def test_stack_independent_storage():
    a = Tensor([1, 2], (2,))
    b = Tensor([3, 4], (2,))

    result = stack((a, b))

    assert result.storage is not a.storage
    assert result.storage is not b.storage


def test_stack_invalid_dim():
    a = Tensor([1, 2], (2,))
    b = Tensor([3, 4], (2,))

    with pytest.raises(IndexError):
        stack((a, b), dim=2)


def test_stack_empty_input():
    with pytest.raises(ValueError):
        stack(())


def test_split_integer_size():
    a = Tensor(list(range(1, 15)), (7, 2))

    parts = split(a, 3, dim=0)

    assert len(parts) == 3
    assert parts[0].shape == (3, 2)
    assert parts[1].shape == (3, 2)
    assert parts[2].shape == (1, 2)


def test_split_custom_sections():
    a = Tensor(list(range(1, 15)), (7, 2))

    parts = split(a, [2, 3, 2], dim=0)

    assert len(parts) == 3
    assert parts[0].shape == (2, 2)
    assert parts[1].shape == (3, 2)
    assert parts[2].shape == (2, 2)


def test_split_dim_1():
    a = Tensor(list(range(1, 13)), (3, 4))

    parts = split(a, 2, dim=1)

    assert len(parts) == 2

    assert parts[0].shape == (3, 2)
    assert parts[1].shape == (3, 2)

    assert parts[0].storage is a.storage
    assert parts[1].storage is a.storage

    assert [
        parts[0][i, j]
        for i in range(3)
        for j in range(2)
    ] == [1, 2, 5, 6, 9, 10]

    assert [
        parts[1][i, j]
        for i in range(3)
        for j in range(2)
    ] == [3, 4, 7, 8, 11, 12]


def test_split_negative_dim():
    a = Tensor(list(range(1, 13)), (3, 4))

    parts = split(a, 2, dim=-1)

    assert len(parts) == 2
    assert parts[0].shape == (3, 2)
    assert parts[1].shape == (3, 2)


def test_split_returns_views():
    a = Tensor([1, 2, 3, 4, 5, 6], (3, 2))

    parts = split(a, 1, dim=0)

    assert parts[0].storage is a.storage

    parts[0][0, 0] = 100

    assert a[0, 0] == 100


def test_split_invalid_sections():
    a = Tensor(list(range(1, 15)), (7, 2))

    with pytest.raises(ValueError):
        split(a, [2, 3, 1], dim=0)


def test_split_invalid_size():
    a = Tensor([1, 2, 3, 4], (4,))

    with pytest.raises(ValueError):
        split(a, 0)


def test_split_invalid_dimension():
    a = Tensor([1, 2, 3, 4], (4,))

    with pytest.raises(IndexError):
        split(a, 2, dim=1)


def test_chunk_dim_0():
    a = Tensor(list(range(1, 29)), (7, 4))

    parts = chunk(a, 3, dim=0)

    assert len(parts) == 3
    assert parts[0].shape == (3, 4)
    assert parts[1].shape == (3, 4)
    assert parts[2].shape == (1, 4)


def test_chunk_dim_1():
    a = Tensor(list(range(1, 13)), (3, 4))

    parts = chunk(a, 3, dim=1)

    assert len(parts) == 2
    assert parts[0].shape == (3, 2)
    assert parts[1].shape == (3, 2)


def test_chunk_more_chunks_than_elements():
    a = Tensor([1, 2, 3], (3,))

    parts = chunk(a, 5)

    assert len(parts) == 3
    assert parts[0].shape == (1,)
    assert parts[1].shape == (1,)
    assert parts[2].shape == (1,)


def test_chunk_negative_dim():
    a = Tensor(list(range(1, 13)), (3, 4))

    parts = chunk(a, 2, dim=-1)

    assert len(parts) == 2
    assert parts[0].shape == (3, 2)
    assert parts[1].shape == (3, 2)


def test_chunk_returns_views():
    a = Tensor([1, 2, 3, 4, 5, 6], (6,))

    parts = chunk(a, 2)

    assert parts[0].storage is a.storage
    assert parts[1].storage is a.storage

    parts[0][0] = 100

    assert a[0] == 100


def test_chunk_invalid_chunks():
    a = Tensor([1, 2, 3, 4], (4,))

    with pytest.raises(ValueError):
        chunk(a, 0)

    with pytest.raises(ValueError):
        chunk(a, -2)


def test_chunk_invalid_dimension():
    a = Tensor([1, 2, 3, 4], (4,))

    with pytest.raises(IndexError):
        chunk(a, 2, dim=1)