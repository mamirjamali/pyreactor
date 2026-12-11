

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
