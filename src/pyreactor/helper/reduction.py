from pyreactor.helper.iteration import iter_coordinates
from pyreactor.tensor import Tensor


def iter_reduction_coordinates(shape, axis, keepdims=False):
    ndim = len(shape)

    if axis < 0:
        axis += ndim

    if axis < 0 or axis >= ndim:
        raise ValueError("axis out of range")

    if keepdims:
        output_shape = (
            shape[:axis] + (1,) + shape[axis + 1:]
        )
    else:
        output_shape = (
            shape[:axis] + shape[axis + 1:]
        )

    for output_coord in iter_coordinates(output_shape):
        input_coords = []

        for axis_index in range(shape[axis]):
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

            input_coords.append(input_coord)

        yield output_coord, input_coords


def reduce_tensor(
    tensor,
    operation,
    initial,
    axis=None,
    keepdims=False,
):
    def reduce_values(values):
        values = iter(values)

        if initial is _NO_INITIAL:
            try:
                result = next(values)
            except StopIteration:
                raise ValueError(
                    "reduction of empty tensor is undefined"
                )
        else:
            result = initial

        for value in values:
            result = operation(result, value)

        return result

    # Reduce all elements
    if axis is None:
        values = (
            tensor._get_integer_indexed(coord)
            for coord in iter_coordinates(tensor.shape)
        )

        result = reduce_values(values)

        output_shape = (
            (1,) * len(tensor.shape)
            if keepdims
            else ()
        )

        return Tensor([result], output_shape)

    # Normalize and validate axis
    ndim = len(tensor.shape)

    if axis < 0:
        axis += ndim

    if axis < 0 or axis >= ndim:
        raise ValueError("axis out of range")

    # Calculate output shape
    output_shape = (
        tensor.shape[:axis] + (1,) + tensor.shape[axis + 1:]
        if keepdims
        else tensor.shape[:axis] + tensor.shape[axis + 1:]
    )

    # Reduce each group along the selected axis
    result = []

    for output_coord, input_coords in iter_reduction_coordinates(
        tensor.shape,
        axis,
        keepdims,
    ):
        values = (
            tensor._get_integer_indexed(coord)
            for coord in input_coords
        )

        result.append(reduce_values(values))

    return Tensor(result, output_shape)

_NO_INITIAL = object()