
from pyreactor.helper.iteration import iter_coordinates


def unary_elementwise(tensor, operation):
    """Apply an operation independently to each tensor element."""

    result = []

    for coord in iter_coordinates(tensor.shape):
        value = tensor._get_integer_indexed(coord)

        result.append(
            operation(value)
        )

    return type(tensor)(result, tensor.shape)
