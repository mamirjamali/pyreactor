from pyreactor.helper.iteration import iter_coordinates


def binary_elementwise(tensor, other, operation):
    from pyreactor.tensor import Tensor

    if isinstance(other, Tensor):
        output_shape = broadcast_shape(tensor.shape, other.shape)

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

        left_value = tensor._get_integer_indexed(left_coord)

        if isinstance(other, Tensor):
            right_coord = broadcast_coordinate(
                output_coord,
                other.shape
            )

            right_value = other._get_integer_indexed(right_coord)

        else:
            right_value = other

        result.append(operation(left_value, right_value))

    return Tensor(result, output_shape)

def broadcast_shape(shape_a, shape_b):
    result = []

    max_ndim = max(len(shape_a), len(shape_b))

    for i in range(1, max_ndim + 1):
        dim_a = shape_a[-i] if i <= len(shape_a) else 1
        dim_b = shape_b[-i] if i <= len(shape_b) else 1

        if dim_a == dim_b:
            result.append(dim_a)

        elif dim_a == 1:
            result.append(dim_b)

        elif dim_b == 1:
            result.append(dim_a)

        else:
            raise ValueError("Shapes are not broadcastable.")

    return tuple(reversed(result))

def broadcast_coordinate(output_coord, input_shape):
    ndim_diff = len(output_coord) - len(input_shape)

    input_coord = []

    for i, dim_size in enumerate(input_shape):
        output_index = output_coord[ndim_diff + i]

        if dim_size == 1:
            input_coord.append(0)
        else:
            input_coord.append(output_index)

    return tuple(input_coord)
