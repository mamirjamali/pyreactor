import math as python_math

from pyreactor.operations.unary_elementwise import unary_elementwise
from pyreactor.helper.iteration import iter_coordinates
from pyreactor.tensor import Tensor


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
    # Sum all elements.
    if axis is None:
        total = 0

        for coord in iter_coordinates(tensor.shape):
            total += tensor._get_integer_indexed(coord)

        if keepdims:
            output_shape = (1,) * len(tensor.shape)
            return Tensor([total], output_shape)

        return Tensor([total], ())

    ndim = len(tensor.shape)

    # Normalize negative axis.
    if axis < 0:
        axis += ndim

    # Validate axis.
    if axis < 0 or axis >= ndim:
        raise ValueError("axis out of range")

    # Calculate output shape.
    if keepdims:
        output_shape = (
            tensor.shape[:axis]
            + (1,)
            + tensor.shape[axis + 1:]
        )
    else:
        output_shape = (
            tensor.shape[:axis]
            + tensor.shape[axis + 1:]
        )

    result = []

    # Iterate over output coordinates.
    for output_coord in iter_coordinates(output_shape):
        total = 0

        # Iterate over the reduced dimension.
        for axis_index in range(tensor.shape[axis]):

            if keepdims:
                input_coord = (
                    output_coord[:axis]
                    + (axis_index,)
                    + output_coord[axis + 1:]
                )
            else:
                input_coord = (
                    output_coord[:axis]
                    + (axis_index,)
                    + output_coord[axis:]
                )

            total += tensor._get_integer_indexed(input_coord)

        result.append(total)

    return Tensor(result, output_shape)


def mean(tensor, axis=None, keepdims=False):
    # Mean of all elements.
    if axis is None:
        count = python_math.prod(tensor.shape)

        if count == 0:
            raise ValueError("mean of empty tensor is undefined")

        total = sum(tensor)

        if keepdims:
            output_shape = (1,) * len(tensor.shape)
        else:
            output_shape = ()

        return Tensor(
            [total.storage[0] / count],
            output_shape
        )

    ndim = len(tensor.shape)

    # Normalize negative axis.
    if axis < 0:
        axis += ndim

    # Validate axis.
    if axis < 0 or axis >= ndim:
        raise ValueError("axis out of range")

    count = tensor.shape[axis]

    if count == 0:
        raise ValueError("mean of empty tensor is undefined")

    # Reuse sum reduction.
    total = sum(
        tensor,
        axis=axis,
        keepdims=keepdims
    )

    result = [
        value / count
        for value in total.storage
    ]

    return Tensor(result, total.shape)


def prod(tensor, axis=None, keepdims=False):
    # Product of all elements.
    if axis is None:
        total = 1

        for coord in iter_coordinates(tensor.shape):
            total *= tensor._get_integer_indexed(coord)

        if keepdims:
            output_shape = (1,) * len(tensor.shape)
        else:
            output_shape = ()

        return Tensor([total], output_shape)

    ndim = len(tensor.shape)

    # Normalize negative axis.
    if axis < 0:
        axis += ndim

    # Validate axis.
    if axis < 0 or axis >= ndim:
        raise ValueError("axis out of range")

    # Calculate output shape.
    if keepdims:
        output_shape = (
            tensor.shape[:axis]
            + (1,)
            + tensor.shape[axis + 1:]
        )
    else:
        output_shape = (
            tensor.shape[:axis]
            + tensor.shape[axis + 1:]
        )

    result = []

    # Iterate over output coordinates.
    for output_coord in iter_coordinates(output_shape):
        total = 1

        # Iterate over the reduced dimension.
        for axis_index in range(tensor.shape[axis]):
            if keepdims:
                input_coord = (
                    output_coord[:axis]
                    + (axis_index,)
                    + output_coord[axis + 1:]
                )
            else:
                input_coord = (
                    output_coord[:axis]
                    + (axis_index,)
                    + output_coord[axis:]
                )

            total *= tensor._get_integer_indexed(input_coord)

        result.append(total)

    return Tensor(result, output_shape)


def min(tensor, axis=None, keepdims=False):
    # Minimum of all elements.
    if axis is None:
        if python_math.prod(tensor.shape) == 0:
            raise ValueError("min of empty tensor is undefined")

        first_coord = next(iter_coordinates(tensor.shape))
        minimum = tensor._get_integer_indexed(first_coord)

        for coord in iter_coordinates(tensor.shape):
            value = tensor._get_integer_indexed(coord)

            if value < minimum:
                minimum = value

        if keepdims:
            output_shape = (1,) * len(tensor.shape)
        else:
            output_shape = ()

        return Tensor([minimum], output_shape)

    ndim = len(tensor.shape)

    # Normalize negative axis.
    if axis < 0:
        axis += ndim

    # Validate axis.
    if axis < 0 or axis >= ndim:
        raise ValueError("axis out of range")

    if tensor.shape[axis] == 0:
        raise ValueError("min of empty tensor is undefined")

    # Calculate output shape.
    if keepdims:
        output_shape = (
            tensor.shape[:axis]
            + (1,)
            + tensor.shape[axis + 1:]
        )
    else:
        output_shape = (
            tensor.shape[:axis]
            + tensor.shape[axis + 1:]
        )

    result = []

    # Iterate over output coordinates.
    for output_coord in iter_coordinates(output_shape):

        # Get the first value along the reduced axis.
        if keepdims:
            first_coord = (
                output_coord[:axis]
                + (0,)
                + output_coord[axis + 1:]
            )
        else:
            first_coord = (
                output_coord[:axis]
                + (0,)
                + output_coord[axis:]
            )

        minimum = tensor._get_integer_indexed(first_coord)

        # Compare the remaining values.
        for axis_index in range(1, tensor.shape[axis]):

            if keepdims:
                input_coord = (
                    output_coord[:axis]
                    + (axis_index,)
                    + output_coord[axis + 1:]
                )
            else:
                input_coord = (
                    output_coord[:axis]
                    + (axis_index,)
                    + output_coord[axis:]
                )

            value = tensor._get_integer_indexed(input_coord)

            if value < minimum:
                minimum = value

        result.append(minimum)

    return Tensor(result, output_shape)


def max(tensor, axis=None, keepdims=False):
    if axis is None:
        if python_math.prod(tensor.shape) == 0:
            raise ValueError("max of empty tensor is undefined")

        first_coord = next(iter_coordinates(tensor.shape))
        maximum = tensor._get_integer_indexed(first_coord)

        for coord in iter_coordinates(tensor.shape):
            value = tensor._get_integer_indexed(coord)

            if value > maximum:
                maximum = value

        if keepdims:
            output_shape = (1,) * len(tensor.shape)
        else:
            output_shape = ()

        return Tensor([maximum], output_shape)

    ndim = len(tensor.shape)

    if axis < 0:
        axis += ndim

    if axis < 0 or axis >= ndim:
        raise ValueError("axis out of range")

    if tensor.shape[axis] == 0:
        raise ValueError("max of empty tensor is undefined")

    if keepdims:
        output_shape = (
            tensor.shape[:axis] + (1,) + tensor.shape[axis + 1:]
        )
    else:
        output_shape = (
            tensor.shape[:axis] + tensor.shape[axis + 1:]
        )

    result = []

    for output_coord in iter_coordinates(output_shape):

        if keepdims:
            first_coord = (
                output_coord[:axis] + (0,) + output_coord[axis + 1:]
            )
        else:
            first_coord = (
                output_coord[:axis] + (0,) + output_coord[axis:]
            )

        maximum = tensor._get_integer_indexed(first_coord)

        for axis_index in range(1, tensor.shape[axis]):

            if keepdims:
                input_coord = (
                    output_coord[:axis]
                    + (axis_index,)
                    + output_coord[axis + 1:]
                )
            else:
                input_coord = (
                    output_coord[:axis]
                    + (axis_index,)
                    + output_coord[axis:]
                )

            value = tensor._get_integer_indexed(input_coord)

            if value > maximum:
                maximum = value

        result.append(maximum)

    return Tensor(result, output_shape)