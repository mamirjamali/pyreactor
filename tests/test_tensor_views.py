import pytest

from pyreactor.tensor import Tensor

def test_integer_index_returns_contiguous_row_view():
    t = Tensor([1, 2, 3, 4, 5, 6], (3, 2))

    row = t[2]

    assert row.shape == (2,)
    assert row.strides == (1,)
    assert row.offset == 4
    assert row[0] == 5
    assert row[1] == 6
    assert row.storage is t.storage


def test_integer_index_returns_strided_row_view():
    t = Tensor([1, 2, 3, 4, 5, 6], (3, 2), strides=(1, 3))

    row = t[2]

    assert row.shape == (2,)
    assert row.strides == (3,)
    assert row.offset == 2
    assert row[0] == 3
    assert row[1] == 6
    assert row.storage is t.storage


def test_tuple_partial_index_returns_view():
    t = Tensor(list(range(24)), (2, 3, 4))

    view = t[1, 2]

    assert view.shape == (4,)
    assert view.strides == (1,)
    assert view.offset == 20
    assert view[0] == 20
    assert view[3] == 23
    assert view.storage is t.storage


def test_nested_views_share_storage():
    t = Tensor(list(range(24)), (2, 3, 4))

    sub_tensor = t[1]
    row = sub_tensor[2]

    assert row.shape == (4,)
    assert row.offset == 20
    assert row.storage is t.storage

    row[1] = 999

    assert t[1, 2, 1] == 999


def test_slice_index_returns_view():
    t = Tensor(list(range(24)), (2, 3, 4))

    view = t[1:2]

    assert view.shape == (1, 3, 4)
    assert view.strides == (12, 4, 1)
    assert view.offset == 12
    assert view[0, 0, 0] == 12
    assert view[0, 2, 3] == 23
    assert view.storage is t.storage


def test_empty_slice_returns_empty_view():
    t = Tensor(list(range(24)), (2, 3, 4))

    view = t[1:1]

    assert view.shape == (0, 3, 4)
    assert view.strides == (12, 4, 1)
    assert view.offset == 12
    assert view.storage is t.storage


def test_slice_view_shares_storage():
    t = Tensor(list(range(24)), (2, 3, 4))

    view = t[1, :, 1:3]

    view[0, 0] = 999

    assert t[1, 0, 1] == 999
    assert view.storage is t.storage


def test_negative_partial_index_returns_view():
    t = Tensor(list(range(24)), (2, 3, 4))
    view = t[-1, -1]

    assert view.shape == (4,)
    assert view.offset == 20
    assert view[0] == 20


def test_transpose_swaps_two_dimensions(matrix_tensor):
    t = matrix_tensor

    transposed = t.transpose(0, 1)

    assert transposed.shape == (3, 2)
    assert transposed.strides == (1, 3)
    assert transposed.offset == t.offset
    assert transposed.storage is t.storage

    assert transposed[0, 0] == 1
    assert transposed[0, 1] == 4
    assert transposed[1, 0] == 2
    assert transposed[1, 1] == 5
    assert transposed[2, 0] == 3
    assert transposed[2, 1] == 6


def test_T_property_reverses_dimensions(matrix_tensor):
    t = matrix_tensor

    transposed = t.T

    assert transposed.shape == (3, 2)
    assert transposed.strides == (1, 3)
    assert transposed.storage is t.storage
    assert transposed[0, 1] == 4
    assert transposed[2, 1] == 6


def test_transpose_rejects_invalid_dimensions():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    with pytest.raises(IndexError):
        t.transpose(0, 2)

    with pytest.raises(IndexError):
        t.transpose(-1, 0)

    with pytest.raises(TypeError):
        t.transpose(0, True)


def test_contiguous_tensor_returns_itself():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = t.contiguous()

    assert result is t
    assert result.storage is t.storage


def test_contiguous_transition_from_transposed_tensor():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    transposed = t.T

    contiguous_t = transposed.contiguous()

    assert contiguous_t is not transposed
    assert contiguous_t.storage is not t.storage
    assert contiguous_t.shape == (3, 2)
    assert contiguous_t.strides == (2, 1)
    assert contiguous_t.storage == [1, 4, 2, 5, 3, 6]

    assert contiguous_t[0, 0] == 1
    assert contiguous_t[0, 1] == 4
    assert contiguous_t[1, 0] == 2
    assert contiguous_t[2, 1] == 6


def test_contiguous_copy_is_independent():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    contiguous_t = t.T.contiguous()

    contiguous_t[0, 0] = 100

    assert t[0, 0] == 1
    assert contiguous_t[0, 0] == 100


def test_contiguous_preserves_nonzero_offset_view():
    t = Tensor(list(range(12)), (3, 4))

    row = t[1]
    result = row.contiguous()

    # This row is already contiguous, even though its offset is nonzero.
    assert result is row
    assert result.offset == 4
    assert result.storage is t.storage
    assert [result[i] for i in range(4)] == [4, 5, 6, 7]


def test_is_contiguous_for_standard_row_major_layout():
    t = Tensor(list(range(24)), (2, 3, 4))

    assert t.strides == (12, 4, 1)
    assert t.is_contiguous()


def test_transposed_tensor_is_not_contiguous():
    t = Tensor(list(range(6)), (2, 3))

    assert not t.T.is_contiguous()