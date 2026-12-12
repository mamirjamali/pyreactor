import pytest

from pyreactor.tensor import Tensor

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


def test_negative_index_assignment():
    t = Tensor([10, 20, 30, 40], (4,))
    t[-1] = 999

    assert t.storage == [10, 20, 30, 999]


def test_partial_scalar_assignment():
    t = Tensor([1, 2, 3, 4, 5, 6], (3, 2))

    t[1] = 99

    assert t.storage == [1, 2, 99, 99, 5, 6]


def test_partial_iterable_assignment():
    t = Tensor([1, 2, 3, 4, 5, 6], (3, 2))

    t[1] = [10, 20]

    assert t.storage == [1, 2, 10, 20, 5, 6]


def test_transposed_assignment_updates_original():
    t = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    transposed = t.transpose(0, 1)
    transposed[0, 1] = 99

    assert t[1, 0] == 99
    assert t.storage[3] == 99


def test_scalar_tensor_assignment():
    t = Tensor([42], ())

    t[()] = 99

    assert t[()] == 99
    assert t.storage == [99]