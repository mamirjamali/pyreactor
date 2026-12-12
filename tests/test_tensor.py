import pytest

from pyreactor.tensor import Tensor
from pyreactor.tensor import concatenate
from pyreactor.tensor import stack
from pyreactor.tensor import split
from pyreactor.tensor import chunk
from pyreactor.helper.broadcasting import (
    broadcast_shape,
    broadcast_coordinate
)
from pyreactor.helper.validation import *


# ---------------------------------------------------------------------------
# Indexing and views
# ---------------------------------------------------------------------------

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


def test_complete_index_returns_scalar():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    assert t[0, 0] == 1
    assert t[1, 2] == 6


def test_slice_index_returns_view():
    t = Tensor(list(range(24)), (2, 3, 4))

    view = t[1:2]

    assert view.shape == (1, 3, 4)
    assert view.strides == (12, 4, 1)
    assert view.offset == 12
    assert view[0, 0, 0] == 12
    assert view[0, 2, 3] == 23
    assert view.storage is t.storage


def test_slice_index_on_middle_axis():
    t = Tensor(list(range(24)), (2, 3, 4))

    view = t[:, 1:3]

    assert view.shape == (2, 2, 4)
    assert view.strides == (12, 4, 1)
    assert view.offset == 4
    assert view[0, 0, 0] == 4
    assert view[1, 1, 3] == 23


def test_slice_index_on_last_axis():
    t = Tensor(list(range(24)), (2, 3, 4))

    view = t[:, :, 1:3]

    assert view.shape == (2, 3, 2)
    assert view.strides == (12, 4, 1)
    assert view.offset == 1
    assert view[0, 0, 0] == 1
    assert view[1, 2, 1] == 22


def test_slice_index_with_step():
    t = Tensor(list(range(24)), (2, 3, 4))

    view = t[:, :, ::2]

    assert view.shape == (2, 3, 2)
    assert view.strides == (12, 4, 2)
    assert view.offset == 0
    assert view[0, 0, 1] == 2
    assert view[1, 2, 1] == 22


def test_mixed_integer_and_slice_indexing():
    t = Tensor(list(range(24)), (2, 3, 4))

    view = t[1, :, 1:3]

    assert view.shape == (3, 2)
    assert view.strides == (4, 1)
    assert view.offset == 13
    assert view[0, 0] == 13
    assert view[1, 1] == 18
    assert view[2, 1] == 22


def test_multiple_slices_with_steps():
    t = Tensor(list(range(24)), (2, 3, 4))

    view = t[1, 0:3:2, 1:4:2]

    assert view.shape == (2, 2)
    assert view.strides == (8, 2)
    assert view.offset == 13

    assert view[0, 0] == 13
    assert view[0, 1] == 15
    assert view[1, 0] == 21
    assert view[1, 1] == 23


def test_partial_slice_preserves_unspecified_dimensions():
    t = Tensor(list(range(24)), (2, 3, 4))

    view = t[1, 1:3]

    assert view.shape == (2, 4)
    assert view.strides == (4, 1)
    assert view.offset == 16
    assert view[0, 0] == 16
    assert view[1, 3] == 23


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


def test_slice_with_default_start_and_stop():
    t = Tensor(list(range(6)), (6,))

    view = t[2:]

    assert view.shape == (4,)
    assert view.strides == (1,)
    assert view.offset == 2
    assert [view[i] for i in range(4)] == [2, 3, 4, 5]


def test_slice_with_non_unit_step_and_nonzero_start():
    t = Tensor(list(range(10)), (10,))

    view = t[1:9:3]

    assert view.shape == (3,)
    assert view.strides == (3,)
    assert view.offset == 1
    assert [view[i] for i in range(3)] == [1, 4, 7]


def test_integer_index_assignment_updates_original_storage():
    t = Tensor([1, 2, 3, 4, 5, 6], (3, 2))

    row = t[2]
    row[0] = 100

    assert row[0] == 100
    assert t[2, 0] == 100
    assert t.storage[4] == 100
    assert row.storage is t.storage


def test_slice_assignment():
    t = Tensor(list(range(6)), (6,))

    t[1:4] = [10, 20, 30]

    assert t.storage == [0, 10, 20, 30, 4, 5]


def test_slice_assignment_with_step():
    t = Tensor(list(range(6)), (6,))

    t[::2] = [10, 20, 30]

    assert t.storage == [10, 1, 20, 3, 30, 5]


def test_slice_assignment_with_nonzero_start_and_step():
    t = Tensor(list(range(10)), (10,))

    t[1:9:3] = [100, 200, 300]

    assert t.storage == [0, 100, 2, 3, 200, 5, 6, 300, 8, 9]


def test_slice_assignment_updates_original_storage():
    t = Tensor(list(range(24)), (2, 3, 4))

    view = t[1, :, 1:3]
    view[:, :] = [10, 20, 30, 40, 50, 60]

    assert t[1, 0, 1] == 10
    assert t[1, 0, 2] == 20
    assert t[1, 1, 1] == 30
    assert t[1, 1, 2] == 40
    assert t[1, 2, 1] == 50
    assert t[1, 2, 2] == 60


def test_mixed_integer_and_slice_assignment():
    t = Tensor(list(range(24)), (2, 3, 4))

    t[1, :, 1:3] = [100, 200, 300, 400, 500, 600]

    assert t[1, 0, 1] == 100
    assert t[1, 0, 2] == 200
    assert t[1, 1, 1] == 300
    assert t[1, 1, 2] == 400
    assert t[1, 2, 1] == 500
    assert t[1, 2, 2] == 600


def test_slice_assignment_with_wrong_number_of_values():
    t = Tensor(list(range(6)), (6,))

    with pytest.raises(ValueError):
        t[1:4] = [10, 20]


def test_slice_assignment_with_too_many_values():
    t = Tensor(list(range(6)), (6,))

    with pytest.raises(ValueError):
        t[1:3] = [10, 20, 30]


def test_slice_assignment_with_scalar_value():
    t = Tensor(list(range(6)), (6,))

    t[1:3] = 99

    assert t.storage == [0, 99, 99, 3, 4, 5]


def test_negative_index_returns_last_element():
    t = Tensor([10, 20, 30, 40], (4,))
    assert t[-1] == 40


def test_negative_index_returns_second_last_element():
    t = Tensor([10, 20, 30, 40], (4,))
    assert t[-2] == 30


def test_negative_index_in_multidimensional_tensor():
    t = Tensor(list(range(24)), (2, 3, 4))
    assert t[-1, -1, -1] == 23


def test_negative_partial_index_returns_view():
    t = Tensor(list(range(24)), (2, 3, 4))
    view = t[-1, -1]

    assert view.shape == (4,)
    assert view.offset == 20
    assert view[0] == 20


def test_negative_index_assignment():
    t = Tensor([10, 20, 30, 40], (4,))
    t[-1] = 999

    assert t.storage == [10, 20, 30, 999]


def test_negative_index_out_of_bounds():
    t = Tensor([10, 20, 30, 40], (4,))

    with pytest.raises(IndexError):
        _ = t[-5]


def test_negative_index_on_empty_dimension():
    t = Tensor([], (0,))

    with pytest.raises(IndexError):
        _ = t[-1]


def test_reverse_slice():
    t = Tensor([10, 20, 30, 40, 50], (5,))

    view = t[::-1]

    assert view.shape == (5,)
    assert view.strides == (-1,)
    assert view.offset == 4

    assert [view[i] for i in range(5)] == [50, 40, 30, 20, 10]


def test_negative_step_slice():
    t = Tensor([10, 20, 30, 40, 50], (5,))

    view = t[4:1:-1]

    assert view.shape == (3,)
    assert view.strides == (-1,)
    assert view.offset == 4

    assert [view[i] for i in range(3)] == [50, 40, 30]


def test_negative_step_with_larger_step():
    t = Tensor(list(range(10)), (10,))

    view = t[::-2]

    assert view.shape == (5,)
    assert view.strides == (-2,)
    assert view.offset == 9

    assert [view[i] for i in range(5)] == [9, 7, 5, 3, 1]


def test_reverse_slice_updates_original_storage():
    t = Tensor([10, 20, 30, 40], (4,))

    view = t[::-1]
    view[0] = 999

    assert t[3] == 999


def test_partial_scalar_assignment():
    t = Tensor([1, 2, 3, 4, 5, 6], (3, 2))

    t[1] = 99

    assert t.storage == [1, 2, 99, 99, 5, 6]


def test_partial_iterable_assignment():
    t = Tensor([1, 2, 3, 4, 5, 6], (3, 2))

    t[1] = [10, 20]

    assert t.storage == [1, 2, 10, 20, 5, 6]


def test_reshape_contiguous_tensor():
    t = Tensor(list(range(6)), (2, 3))

    result = t.reshape(3, 2)

    assert result.shape == (3, 2)
    assert result.strides == (2, 1)
    assert result.storage is t.storage


def test_reshape_preserves_offset():
    t = Tensor(list(range(12)), (3, 4))
    view = t[1:, :]

    result = view.reshape(4, 2)

    assert result.shape == (4, 2)
    assert result.offset == 4
    assert result.storage is t.storage


def test_reshape_different_number_of_elements():
    t = Tensor(list(range(6)), (2, 3))

    with pytest.raises(ValueError):
        t.reshape(4, 2)


def test_reshape_non_contiguous_tensor():
    t = Tensor(list(range(6)), (2, 3))
    transposed = t.transpose(0, 1)

    result = transposed.reshape(6)

    assert result.shape == (6,)
    assert result.storage is not transposed.storage
    assert result.storage == [0, 3, 1, 4, 2, 5]


def test_reshape_infer_one_dimension():
    t = Tensor(list(range(12)), (3, 4))

    result = t.reshape(3, -1)

    assert result.shape == (3, 4)
    assert result.strides == (4, 1)


def test_reshape_infer_flattened_dimension():
    t = Tensor(list(range(12)), (3, 4))

    result = t.reshape(-1)

    assert result.shape == (12,)
    assert result.strides == (1,)


def test_reshape_infer_multiple_dimensions():
    t = Tensor(list(range(24)), (2, 3, 4))

    result = t.reshape(4, -1)

    assert result.shape == (4, 6)
    assert result.strides == (6, 1)


def test_reshape_multiple_inferred_dimensions():
    t = Tensor(list(range(12)), (3, 4))

    with pytest.raises(ValueError):
        t.reshape(-1, -1)


def test_reshape_invalid_inferred_dimension():
    t = Tensor(list(range(12)), (3, 4))

    with pytest.raises(ValueError):
        t.reshape(5, -1)


def test_flatten_2d_tensor():
    t = Tensor(list(range(12)), (3, 4))

    result = t.flatten()

    assert result.shape == (12,)
    assert result.strides == (1,)
    assert result.storage is t.storage


def test_flatten_3d_tensor():
    t = Tensor(list(range(24)), (2, 3, 4))

    result = t.flatten()

    assert result.shape == (24,)
    assert result.strides == (1,)


def test_flatten_preserves_offset():
    t = Tensor(list(range(12)), (3, 4))
    view = t[1:, :]

    result = view.flatten()

    assert result.shape == (8,)
    assert result.offset == 4
    assert result.storage is t.storage


def test_flatten_non_contiguous_tensor():
    t = Tensor(list(range(6)), (2, 3))
    transposed = t.transpose(0, 1)

    result = transposed.flatten()

    assert result.shape == (6,)
    assert result.strides == (1,)
    assert result.storage == [0, 3, 1, 4, 2, 5]
    assert result.storage is not transposed.storage

    # Original tensor remains unchanged
    assert transposed.shape == (3, 2)
    assert transposed.strides == (1, 3)

def test_squeeze_all_singleton_dimensions():
    t = Tensor(list(range(12)), (1, 3, 1, 4))

    result = t.squeeze()

    assert result.shape == (3, 4)
    assert result.storage is t.storage


def test_squeeze_specific_dimension():
    t = Tensor(list(range(12)), (1, 3, 4))

    result = t.squeeze(0)

    assert result.shape == (3, 4)


def test_squeeze_non_singleton_dimension():
    t = Tensor(list(range(12)), (1, 3, 4))

    result = t.squeeze(1)

    assert result.shape == (1, 3, 4)


def test_unsqueeze_at_beginning():
    t = Tensor(
        [1, 2, 3, 4, 5, 6],
        (2, 3)
    )

    result = t.unsqueeze(0)

    assert result.shape == (1, 2, 3)
    assert result.strides == (6, 3, 1)
    assert result.storage is t.storage


def test_unsqueeze_in_middle():
    t = Tensor(
        [1, 2, 3, 4, 5, 6],
        (2, 3)
    )

    result = t.unsqueeze(1)

    assert result.shape == (2, 1, 3)
    assert result.strides == (3, 3, 1)
    assert result.storage is t.storage


def test_unsqueeze_at_end():
    t = Tensor(
        [1, 2, 3, 4, 5, 6],
        (2, 3)
    )

    result = t.unsqueeze(2)

    assert result.shape == (2, 3, 1)
    assert result.strides == (3, 1, 1)
    assert result.storage is t.storage


def test_unsqueeze_negative_dim():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = t.unsqueeze(-1)

    assert result.shape == (2, 3, 1)
    assert result.strides == (3, 1, 1)


def test_unsqueeze_negative_dim_at_beginning():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = t.unsqueeze(-3)

    assert result.shape == (1, 2, 3)
    assert result.strides == (6, 3, 1)


def test_unsqueeze_invalid_dim():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    with pytest.raises(IndexError):
        t.unsqueeze(3)

    with pytest.raises(IndexError):
        t.unsqueeze(-4)


def test_unsqueeze_invalid_dim_type():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    with pytest.raises(TypeError):
        t.unsqueeze(1.5)


def test_unsqueeze_preserves_offset():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    view = t[:, 1:]

    result = view.unsqueeze(0)

    assert result.offset == view.offset
    assert result.storage is view.storage


def test_unsqueeze_preserves_data():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = t.unsqueeze(1)

    assert result[0, 0, 0] == t[0, 0]
    assert result[0, 0, 1] == t[0, 1]
    assert result[1, 0, 2] == t[1, 2]
# ---------------------------------------------------------------------------
# Ellipsis
# ---------------------------------------------------------------------------

def test_ellipsis_at_end():
    t = Tensor(list(range(24)), (2, 3, 4))

    result = t[..., 0]

    assert result.shape == (2, 3)


def test_ellipsis_at_start():
    t = Tensor(list(range(24)), (2, 3, 4))

    result = t[0, ...]

    assert result.shape == (3, 4)


def test_ellipsis_in_middle():
    t = Tensor(list(range(24)), (2, 3, 4))

    result = t[1, ..., 2]

    assert result.shape == (3,)


def test_ellipsis_alone():
    t = Tensor(list(range(24)), (2, 3, 4))

    result = t[...]

    assert result.shape == (2, 3, 4)


def test_multiple_ellipsis_raises():
    t = Tensor(list(range(24)), (2, 3, 4))

    with pytest.raises(IndexError):
        t[..., ..., 0]


def test_permute_2d():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = t.permute(1, 0)

    assert result.shape == (3, 2)
    assert result.strides == (1, 3)


def test_permute_3d():
    t = Tensor(list(range(1, 25)), (2, 3, 4))

    result = t.permute(2, 0, 1)

    assert result.shape == (4, 2, 3)
    assert result.strides == (1, 12, 4)


def test_permute_data():
    t = Tensor(list(range(1, 25)), (2, 3, 4))

    result = t.permute(2, 0, 1)

    assert result[0, 0, 0] == t[0, 0, 0]
    assert result[0, 1, 0] == t[1, 0, 0]
    assert result[1, 0, 0] == t[0, 0, 1]
    assert result[3, 1, 2] == t[1, 2, 3]


def test_permute_shares_storage():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = t.permute(1, 0)

    assert result.storage is t.storage

    result[0, 0] = 100

    assert t[0, 0] == 100


def test_permute_negative_dims():
    t = Tensor(list(range(1, 25)), (2, 3, 4))

    result = t.permute(-1, -3, -2)

    assert result.shape == (4, 2, 3)
    assert result.strides == (1, 12, 4)


def test_permute_tuple_input():
    t = Tensor(list(range(1, 25)), (2, 3, 4))

    result = t.permute((2, 0, 1))

    assert result.shape == (4, 2, 3)


def test_permute_invalid_dimension_count():
    t = Tensor(list(range(1, 25)), (2, 3, 4))

    with pytest.raises(ValueError):
        t.permute(0, 1)


def test_permute_duplicate_dimensions():
    t = Tensor(list(range(1, 25)), (2, 3, 4))

    with pytest.raises(ValueError):
        t.permute(0, 0, 2)


def test_permute_out_of_range():
    t = Tensor(list(range(1, 25)), (2, 3, 4))

    with pytest.raises(IndexError):
        t.permute(0, 1, 3)


def test_permute_invalid_dimension_type():
    t = Tensor(list(range(1, 25)), (2, 3, 4))

    with pytest.raises(TypeError):
        t.permute(0, 1.5, 2)


def test_permute_preserves_offset():
    t = Tensor(list(range(1, 13)), (3, 4))
    view = t[:, 1:]

    result = view.permute(1, 0)

    assert result.shape == (3, 3)
    assert result.offset == view.offset
    assert result.storage is view.storage


def test_expand_basic():
    t = Tensor([10, 20, 30], (1, 3))

    result = t.expand(4, 3)

    assert result.shape == (4, 3)
    assert result.strides == (0, 1)


def test_expand_multiple_dimensions():
    t = Tensor([10, 20, 30], (1, 3, 1))

    result = t.expand(4, 3, 5)

    assert result.shape == (4, 3, 5)
    assert result.strides == (0, 1, 0)


def test_expand_add_dimensions():
    t = Tensor([10, 20, 30], (3,))

    result = t.expand(2, 4, 3)

    assert result.shape == (2, 4, 3)
    assert result.strides == (0, 0, 1)


def test_expand_same_shape():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = t.expand(2, 3)

    assert result.shape == (2, 3)
    assert result.strides == (3, 1)
    assert result.storage is t.storage


def test_expand_tuple_input():
    t = Tensor([10, 20, 30], (1, 3))

    result = t.expand((4, 3))

    assert result.shape == (4, 3)
    assert result.strides == (0, 1)


def test_expand_negative_one():
    t = Tensor([1, 2, 3, 4, 5, 6], (1, 3))

    result = t.expand(4, -1)

    assert result.shape == (4, 3)
    assert result.strides == (0, 1)


def test_expand_invalid_dimension():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    with pytest.raises(ValueError):
        t.expand(4, 3)


def test_expand_fewer_dimensions():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    with pytest.raises(ValueError):
        t.expand(3)


def test_expand_invalid_negative_dimension():
    t = Tensor([1, 2, 3], (1, 3))

    with pytest.raises(ValueError):
        t.expand(-2, 3)


def test_expand_invalid_dimension_type():
    t = Tensor([1, 2, 3], (1, 3))

    with pytest.raises(TypeError):
        t.expand(4, 3.5)


def test_expand_shares_storage():
    t = Tensor([10, 20, 30], (1, 3))

    result = t.expand(4, 3)

    assert result.storage is t.storage

    result[2, 1] = 100

    assert t[0, 1] == 100


def test_expand_preserves_offset():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    view = t[:, 1:]

    result = view.expand(2, 2)

    assert result.offset == view.offset
    assert result.storage is view.storage

# =========================
# Repeat
# =========================

def test_repeat_1d():
    t = Tensor([10, 20, 30], (3,))

    result = t.repeat(2)

    assert result.shape == (6,)
    assert result.storage == [10, 20, 30, 10, 20, 30]


def test_repeat_2d():
    t = Tensor([1, 2, 3, 4], (2, 2))

    result = t.repeat(2, 3)

    assert result.shape == (4, 6)
    assert result.storage == [
        1, 2, 1, 2, 1, 2,
        3, 4, 3, 4, 3, 4,
        1, 2, 1, 2, 1, 2,
        3, 4, 3, 4, 3, 4,
    ]


def test_repeat_3d():
    t = Tensor(list(range(1, 9)), (2, 2, 2))

    result = t.repeat(2, 1, 2)

    assert result.shape == (4, 2, 4)
    assert result.storage == [
        1, 2, 1, 2,
        3, 4, 3, 4,
        5, 6, 5, 6,
        7, 8, 7, 8,

        1, 2, 1, 2,
        3, 4, 3, 4,
        5, 6, 5, 6,
        7, 8, 7, 8,
    ]


def test_repeat_with_tuple():
    t = Tensor([1, 2], (2,))

    result = t.repeat((3,))

    assert result.shape == (6,)
    assert result.storage == [1, 2, 1, 2, 1, 2]


def test_repeat_with_list():
    t = Tensor([1, 2], (2,))

    result = t.repeat([2])

    assert result.shape == (4,)
    assert result.storage == [1, 2, 1, 2]


def test_repeat_one():
    t = Tensor([1, 2, 3], (3,))

    result = t.repeat(1)

    assert result.shape == (3,)
    assert result.storage == [1, 2, 3]


def test_repeat_zero():
    t = Tensor([1, 2, 3], (3,))

    result = t.repeat(0)

    assert result.shape == (0,)
    assert result.storage == []


def test_repeat_zero_in_one_dimension():
    t = Tensor([1, 2, 3, 4], (2, 2))

    result = t.repeat(0, 2)

    assert result.shape == (0, 4)
    assert result.storage == []


def test_repeat_shares_no_storage():
    t = Tensor([1, 2, 3], (3,))

    result = t.repeat(2)

    assert result.storage is not t.storage


def test_repeat_modification_does_not_affect_original():
    t = Tensor([1, 2, 3], (3,))

    result = t.repeat(2)
    result[0] = 100

    assert t.storage == [1, 2, 3]


def test_repeat_modification_does_not_affect_result():
    t = Tensor([1, 2, 3], (3,))

    result = t.repeat(2)
    t[0] = 100

    assert result.storage == [1, 2, 3, 1, 2, 3]


def test_repeat_non_contiguous_tensor():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))
    transposed = t.transpose(0, 1)

    result = transposed.repeat(2, 1)

    assert result.shape == (6, 2)

    # Check logical values, not just physical storage order.
    assert result[0, 0] == 1
    assert result[0, 1] == 4
    assert result[1, 0] == 2
    assert result[1, 1] == 5
    assert result[2, 0] == 3
    assert result[2, 1] == 6
    assert result[3, 0] == 1
    assert result[3, 1] == 4
    assert result[4, 0] == 2
    assert result[4, 1] == 5
    assert result[5, 0] == 3
    assert result[5, 1] == 6


def test_repeat_invalid_number_of_dimensions():
    t = Tensor([1, 2, 3, 4], (2, 2))

    with pytest.raises(ValueError):
        t.repeat(2)


def test_repeat_negative_value():
    t = Tensor([1, 2, 3], (3,))

    with pytest.raises(ValueError):
        t.repeat(-1)


def test_repeat_float_value():
    t = Tensor([1, 2, 3], (3,))

    with pytest.raises(TypeError):
        t.repeat(2.5)


def test_repeat_bool_value():
    t = Tensor([1, 2, 3], (3,))

    with pytest.raises(TypeError):
        t.repeat(True)
    t = Tensor([1, 2, 3], (3,))

    with pytest.raises(TypeError):
        t.repeat(True)

# ---------------------------------------------------------------------------
# Transposition
# ---------------------------------------------------------------------------

def test_transpose_swaps_two_dimensions():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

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


def test_transposed_assignment_updates_original():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    transposed = t.transpose(0, 1)
    transposed[0, 1] = 99

    assert t[1, 0] == 99
    assert t.storage[3] == 99


def test_T_property_reverses_dimensions():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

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


# ---------------------------------------------------------------------------
# Contiguous tensors
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Contiguity and metadata
# ---------------------------------------------------------------------------

def test_is_contiguous_for_standard_row_major_layout():
    t = Tensor(list(range(24)), (2, 3, 4))

    assert t.strides == (12, 4, 1)
    assert t.is_contiguous()


def test_transposed_tensor_is_not_contiguous():
    t = Tensor(list(range(6)), (2, 3))

    assert not t.T.is_contiguous()


def test_invalid_shape_dimension_type():
    with pytest.raises(TypeError):
        Tensor([1, 2], (2, True))


def test_negative_shape_dimension_is_rejected():
    with pytest.raises(ValueError):
        Tensor([], (2, -1))


def test_invalid_stride_count_is_rejected():
    with pytest.raises(ValueError):
        Tensor([1, 2, 3, 4], (2, 2), strides=(1,))


def test_negative_stride_is_rejected():
    with pytest.raises(ValueError):
        Tensor([1, 2, 3], (3,), strides=(-1,))


def test_invalid_stride_type_is_rejected():
    with pytest.raises(TypeError):
        Tensor([1, 2, 3], (3,), strides=(1.5,))


def test_invalid_offset_type_is_rejected():
    with pytest.raises(TypeError):
        Tensor([1, 2, 3], (3,), offset=True)


def test_negative_offset_is_rejected():
    with pytest.raises(ValueError):
        Tensor([1, 2, 3], (3,), offset=-1)


def test_offset_beyond_storage_is_rejected():
    with pytest.raises(ValueError):
        Tensor([1, 2, 3], (1,), offset=4)


def test_metadata_exceeding_storage_is_rejected():
    with pytest.raises(ValueError):
        Tensor([1, 2, 3], (2, 2))


# ---------------------------------------------------------------------------
# Index validation
# ---------------------------------------------------------------------------

def test_too_many_indices_are_rejected():
    t = Tensor([1, 2, 3, 4], (2, 2))

    with pytest.raises(IndexError):
        _ = t[0, 1, 0]


def test_out_of_bounds_indices_are_rejected():
    t = Tensor([1, 2, 3, 4], (2, 2))

    with pytest.raises(IndexError):
        _ = t[2, 0]

    with pytest.raises(IndexError):
        _ = t[0, -3]


def test_boolean_indices_are_rejected():
    t = Tensor([1, 2, 3], (3,))

    with pytest.raises(TypeError):
        _ = t[True]

    with pytest.raises(TypeError):
        t[False] = 10


def test_non_integer_indices_are_rejected():
    t = Tensor([1, 2, 3], (3,))

    with pytest.raises(TypeError):
        _ = t[1.5]


def test_non_tuple_non_integer_indices_are_rejected():
    t = Tensor([1, 2, 3], (3,))

    with pytest.raises(TypeError):
        _ = t[[1]]


def test_slice_accepts_negative_step():
    t = Tensor(list(range(5)), (5,))

    view = t[::-1]

    assert view.shape == (5,)
    assert view.strides == (-1,)
    assert view.offset == 4


def test_slice_rejects_zero_step():
    t = Tensor(list(range(5)), (5,))

    with pytest.raises(ValueError):
        _ = t[::0]


def test_slice_rejects_unsupported_index_type():
    t = Tensor(list(range(5)), (5,))

    with pytest.raises(TypeError):
        _ = t[1.5:4]


def test_slice_rejects_too_many_indices():
    t = Tensor(list(range(24)), (2, 3, 4))

    with pytest.raises(IndexError):
        _ = t[:, :, :, :]


def test_normalize_single_index():
    assert normalize_indices(1) == (1,)


def test_normalize_ellipsis():
    assert normalize_indices(Ellipsis) == (Ellipsis,)


def test_normalize_tuple():
    assert normalize_indices((1, slice(None))) == (1, slice(None))


def test_validate_multiple_ellipsis():
    with pytest.raises(IndexError):
        validate_indices_syntax((Ellipsis, Ellipsis), 3)


def test_validate_too_many_indices():
    with pytest.raises(IndexError):
        validate_indices_syntax((1, 2, 3, 4), 3)


def test_expand_ellipsis():
    result = expand_ellipsis((1, Ellipsis, 2), 4)
    assert result == (1, slice(None), slice(None), 2)


def test_expand_missing_dimensions():
    result = expand_missing_dimensions((1,), 3)
    assert result == (1, slice(None), slice(None))


def test_expand_missing_dimensions_no_change():
    result = expand_missing_dimensions((1, 2), 2)
    assert result == (1, 2)


def test_new_axis_at_beginning():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = t[None, :, :]

    assert result.shape == (1, 2, 3)
    assert result.storage is t.storage


def test_new_axis_in_middle():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = t[:, None, :]

    assert result.shape == (2, 1, 3)


def test_new_axis_at_end():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = t[:, :, None]

    assert result.shape == (2, 3, 1)


def test_new_axis_with_integer_index():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = t[None, 1]

    assert result.shape == (1, 3)


def test_new_axis_with_ellipsis_at_beginning():
    t = Tensor(list(range(24)), (2, 3, 4))

    result = t[None, ..., 1]

    assert result.shape == (1, 2, 3)
    assert result.strides == (0, 12, 4)
    assert result.storage is t.storage


def test_ellipsis_with_new_axis_at_end():
    t = Tensor(list(range(24)), (2, 3, 4))

    result = t[..., None]

    assert result.shape == (2, 3, 4, 1)
    assert result.strides == (12, 4, 1, 0)


def test_new_axis_on_both_sides_of_ellipsis():
    t = Tensor(list(range(24)), (2, 3, 4))

    result = t[None, ..., None]

    assert result.shape == (1, 2, 3, 4, 1)
    assert result.strides == (0, 12, 4, 1, 0)


def test_new_axis_with_ellipsis_in_middle():
    t = Tensor(list(range(24)), (2, 3, 4))

    result = t[:, None, ..., 1]

    assert result.shape == (2, 1, 3)
    assert result.strides == (12, 0, 4)
# ---------------------------------------------------------------------------
# Scalar and empty tensors
# ---------------------------------------------------------------------------

def test_scalar_tensor():
    t = Tensor([42], ())

    assert t.shape == ()
    assert t.strides == ()
    assert t.is_contiguous()
    assert t[()] == 42


def test_scalar_tensor_assignment():
    t = Tensor([42], ())

    t[()] = 99

    assert t[()] == 99
    assert t.storage == [99]


def test_scalar_tensor_requires_storage():
    with pytest.raises(ValueError):
        Tensor([], ())


def test_empty_tensor_with_zero_dimension():
    t = Tensor([], (0, 3))

    assert t.shape == (0, 3)
    assert t.strides == (3, 1)
    assert t.is_contiguous()
    assert t.contiguous() is t


def test_empty_tensor_rejects_indexing():
    t = Tensor([], (0, 3))

    with pytest.raises(IndexError):
        _ = t[0]


def test_empty_tensor_with_offset_at_storage_end():
    t = Tensor([1, 2, 3], (0, 3), offset=3)

    assert t.shape == (0, 3)
    assert t.offset == 3


def test_empty_tensor_offset_beyond_storage_is_rejected():
    with pytest.raises(ValueError):
        Tensor([], (0, 3), offset=1)


def test_slice_on_empty_tensor():
    t = Tensor([], (0, 3))

    view = t[:]

    assert view.shape == (0, 3)
    assert view.strides == (3, 1)
    assert view.offset == 0
    assert view.storage is t.storage

# =========================
# Concatenate
# =========================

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

# =========================
# Stack
# =========================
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
# =========================
# Stack
# =========================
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
# =========================
# Chunck
# =========================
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
# ====================================================
# Tensor Mathematics & Operations
# ====================================================

# =========================
# Addition
# =========================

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


# =========================
# Subtraction
# =========================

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


# =========================
# Multiplication
# =========================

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


# =========================
# Division
# =========================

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


# =========================
# Non-contiguous tensors
# =========================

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


# =========================
# Validation
# =========================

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

# =========================
# Broadcasting
# =========================
def test_broadcast_shape_same():
    assert broadcast_shape((2, 3), (2, 3)) == (2, 3)


def test_broadcast_shape_vector():
    assert broadcast_shape((2, 3), (3,)) == (2, 3)


def test_broadcast_shape_column_vector():
    assert broadcast_shape((3, 1), (1, 4)) == (3, 4)


def test_broadcast_shape_multiple_dimensions():
    assert broadcast_shape((4, 1, 3), (1, 5, 1)) == (4, 5, 3)


def test_broadcast_shape_incompatible():
    with pytest.raises(ValueError):
        broadcast_shape((2, 3), (2,))


def test_broadcast_shape_scalar_shape():
    assert broadcast_shape((), (2, 3)) == (2, 3)


def test_broadcast_shape_both_scalars():
    assert broadcast_shape((), ()) == ()


def test_broadcast_coordinate_vector():
    assert broadcast_coordinate((1, 2), (3,)) == (2,)


def test_broadcast_coordinate_column():
    assert broadcast_coordinate((1, 2), (2, 1)) == (1, 0)


def test_broadcast_coordinate_multiple_dimensions():
    assert broadcast_coordinate(
        (3, 4, 2),
        (1, 4, 1)
    ) == (0, 4, 0)


def test_broadcast_coordinate_same_shape():
    assert broadcast_coordinate(
        (1, 2),
        (2, 3)
    ) == (1, 2)


def test_broadcast_coordinate_scalar():
    assert broadcast_coordinate((1, 2), ()) == ()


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