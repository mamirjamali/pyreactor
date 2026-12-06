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