import math as python_math
import operator

from pyreactor.tensor import Tensor
from pyreactor.operations.unary_elementwise import unary_elementwise
from pyreactor.helper.iteration import iter_coordinates
from pyreactor.helper.reduction import iter_reduction_coordinates, reduce_tensor, _NO_INITIAL


def sqrt(tensor):
    """Calculate the square root of each tensor element."""
    return unary_elementwise(tensor, python_math.sqrt)


def exp(tensor):
    """Calculate e raised to the power of each tensor element."""
    return unary_elementwise(tensor, python_math.exp)


def log(tensor):
    """Calculate the natural logarithm of each tensor element."""
    return unary_elementwise(tensor, python_math.log)


def sin(tensor):
    """Calculate the sine of each tensor element (in radians)."""
    return unary_elementwise(tensor, python_math.sin)


def cos(tensor):
    """Calculate the cosine of each tensor element (in radians)."""
    return unary_elementwise(tensor, python_math.cos)


def tan(tensor):
    """Calculate the tangent of each tensor element (in radians)."""
    return unary_elementwise(tensor, python_math.tan)


def pow(tensor, exponent):
    """Calculate the element-wise power of a tensor."""
    return tensor ** exponent


def sum(tensor, axis=None, keepdims=False):
    return reduce_tensor(
        tensor,
        operation=operator.add,
        initial=0,
        axis=axis,
        keepdims=keepdims,
    )


def prod(tensor, axis=None, keepdims=False):
    return reduce_tensor(
        tensor,
        operation=operator.mul,
        initial=1,
        axis=axis,
        keepdims=keepdims,
    )

def min(tensor, axis=None, keepdims=False):
    return reduce_tensor(
        tensor,
        operation=lambda a, b: a if a < b else b,
        initial=_NO_INITIAL,
        axis=axis,
        keepdims=keepdims,
    )

def max(tensor, axis=None, keepdims=False):
    return reduce_tensor(
        tensor,
        operation=lambda a, b: a if a > b else b,
        initial=_NO_INITIAL,
        axis=axis,
        keepdims=keepdims,
    )

def mean(tensor, axis=None, keepdims=False):
    if axis is None:
        count = python_math.prod(tensor.shape)
    else:
        ndim = len(tensor.shape)

        if axis < 0:
            axis += ndim

        if axis < 0 or axis >= ndim:
            raise ValueError("axis out of range")

        count = tensor.shape[axis]

    if count == 0:
        raise ValueError("mean of empty tensor is undefined")

    total = sum(
        tensor,
        axis=axis,
        keepdims=keepdims,
    )

    result = [
        value / count
        for value in total.storage
    ]

    return Tensor(result, total.shape)