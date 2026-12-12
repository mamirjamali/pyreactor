import pytest

from pyreactor.tensor import Tensor


@pytest.fixture
def matrix_tensor():
    return Tensor([1, 2, 3, 4, 5, 6], (2, 3))
