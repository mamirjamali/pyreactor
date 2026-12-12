import pytest

from pyreactor.tensor import Tensor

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