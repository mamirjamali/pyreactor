import pytest

from pyreactor.tensor import Tensor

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


def test_scalar_tensor():
    t = Tensor([42], ())

    assert t.shape == ()
    assert t.strides == ()
    assert t.is_contiguous()
    assert t[()] == 42


def test_empty_tensor_with_zero_dimension():
    t = Tensor([], (0, 3))

    assert t.shape == (0, 3)
    assert t.strides == (3, 1)
    assert t.is_contiguous()
    assert t.contiguous() is t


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


def test_scalar_tensor_requires_storage():
    with pytest.raises(ValueError):
        Tensor([], ())


def test_empty_tensor_with_offset_at_storage_end():
    t = Tensor([1, 2, 3], (0, 3), offset=3)

    assert t.shape == (0, 3)
    assert t.offset == 3


def test_empty_tensor_offset_beyond_storage_is_rejected():
    with pytest.raises(ValueError):
        Tensor([], (0, 3), offset=1)