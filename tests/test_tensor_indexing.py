import pytest

from pyreactor.tensor import Tensor
from pyreactor.helper.validation import (
    expand_ellipsis,
    expand_missing_dimensions,
    normalize_indices,
    validate_indices_syntax,
)

def test_complete_index_returns_scalar():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    assert t[0, 0] == 1
    assert t[1, 2] == 6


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


def test_negative_index_returns_last_element():
    t = Tensor([10, 20, 30, 40], (4,))
    assert t[-1] == 40


def test_negative_index_returns_second_last_element():
    t = Tensor([10, 20, 30, 40], (4,))
    assert t[-2] == 30


def test_negative_index_in_multidimensional_tensor():
    t = Tensor(list(range(24)), (2, 3, 4))
    assert t[-1, -1, -1] == 23


def test_negative_index_out_of_bounds():
    t = Tensor([10, 20, 30, 40], (4,))

    with pytest.raises(IndexError):
        _ = t[-5]


def test_negative_index_on_empty_dimension():
    t = Tensor([], (0,))

    with pytest.raises(IndexError):
        _ = t[-1]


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


def test_empty_tensor_rejects_indexing():
    t = Tensor([], (0, 3))

    with pytest.raises(IndexError):
        _ = t[0]


def test_slice_on_empty_tensor():
    t = Tensor([], (0, 3))

    view = t[:]

    assert view.shape == (0, 3)
    assert view.strides == (3, 1)
    assert view.offset == 0
    assert view.storage is t.storage


def test_reverse_slice():
    t = Tensor([10, 20, 30, 40, 50], (5,))

    view = t[::-1]

    assert view.shape == (5,)
    assert view.strides == (-1,)
    assert view.offset == 4

    assert [view[i] for i in range(5)] == [50, 40, 30, 20, 10]


def test_reverse_slice_updates_original_storage():
    t = Tensor([10, 20, 30, 40], (4,))

    view = t[::-1]
    view[0] = 999

    assert t[3] == 999