from pyreactor.helper.iteration import iter_coordinates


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