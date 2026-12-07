from pyreactor.helper.iteration import iter_coordinates


def binary_elementwise(tensor, other, operation):
    from pyreactor.tensor import Tensor

    if isinstance(other, Tensor):
        if tensor.shape != other.shape:
            raise ValueError("Tensors must have the same shape.")

    elif isinstance(other, (int, float)):
        pass

    else:
        raise TypeError("Operand must be a Tensor or a numeric scalar.")

    result = []

    for coord in iter_coordinates(tensor.shape):
        left_value = tensor._get_integer_indexed(coord)

        if isinstance(other, Tensor):
            right_value = other._get_integer_indexed(coord)
        else:
            right_value = other

        result.append(operation(left_value, right_value))

    return Tensor(result, tensor.shape)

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
