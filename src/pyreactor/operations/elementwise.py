
from pyreactor.helper.iteration import iter_coordinates
from pyreactor.helper.broadcasting import (
    broadcast_shape,
    broadcast_coordinate,
)


def elementwise(tensor, other, operation):

    if isinstance(other, type(tensor)):
        output_shape = broadcast_shape(
            tensor.shape,
            other.shape
        )

    elif isinstance(other, (int, float)):
        output_shape = tensor.shape

    else:
        raise TypeError(
            "Operand must be a Tensor or a numeric scalar."
        )

    result = []

    for output_coord in iter_coordinates(output_shape):

        left_coord = broadcast_coordinate(
            output_coord,
            tensor.shape
        )

        left_value = tensor._get_integer_indexed(
            left_coord
        )

        if isinstance(other, type(tensor)):

            right_coord = broadcast_coordinate(
                output_coord,
                other.shape
            )

            right_value = other._get_integer_indexed(
                right_coord
            )

        else:
            right_value = other

        result.append(
            operation(left_value, right_value)
        )

    return type(tensor)(result, output_shape)
