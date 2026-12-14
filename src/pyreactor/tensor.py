
from __future__ import annotations

import math
import operator

from collections.abc import Iterable, MutableSequence
from typing import Any

from pyreactor.operations.elementwise import elementwise
from pyreactor.operations.unary_elementwise import unary_elementwise
from pyreactor.helper.iteration import iter_coordinates
from pyreactor.helper.validation import (
    validate_indices,
    validate_metadata,
    validate_shape,
    validate_strides,
    validate_boolean_tensor,
    is_integer_indices,
    prepare_getitem_indices,
    prepare_setitem_indices,
)


class Tensor:
    """A strided tensor view over a flat mutable storage sequence.

    Shape describes the logical dimensions. Strides and offset are measured
    in storage elements. Views share storage with the tensor they originate
    from.

    Integer indexing selects the first axis. Tuple indexing can select
    multiple axes, returning a view for partial indices and a scalar for
    complete indices.
    """

    def __init__(
        self,
        storage: MutableSequence[Any],
        shape: Iterable[int],
        strides: Iterable[int] | None = None,
        offset: int = 0,
    ) -> None:
        """Create a tensor over storage with the specified layout."""
        self.storage = storage

        # Validate shape before using it to calculate default strides.
        self.shape = validate_shape(shape)

        if strides is None:
            self.strides = self._compute_contiguous_strides(self.shape)
        else:
            self.strides = validate_strides(strides, len(self.shape))

        self.offset = offset

        validate_metadata(
            storage_length=len(self.storage),
            shape=self.shape,
            strides=self.strides,
            offset=self.offset,
        )

    @staticmethod
    def _compute_contiguous_strides(
        shape: tuple[int, ...],
    ) -> tuple[int, ...]:
        """Calculate standard row-major strides for a shape."""
        strides = [0] * len(shape)
        stride = 1

        for axis in range(len(shape) - 1, -1, -1):
            strides[axis] = stride
            stride *= shape[axis]

        return tuple(strides)

    def _storage_index(
        self,
        indices: tuple[int, ...],
        *,
        allow_partial: bool = False,
    ) -> int:
        """Translate logical coordinates into a physical storage index."""
        indices = validate_indices(
            indices,
            self.shape,
            allow_partial=allow_partial,
        )

        storage_index = self.offset

        for axis, coordinate in enumerate(indices):
            storage_index += self.strides[axis] * coordinate

        return storage_index

    def _create_view(
        self,
        shape: Iterable[int],
        strides: Iterable[int],
        offset: int,
    ) -> "Tensor":
        """Create a validated view that shares this tensor's storage."""
        return Tensor(
            storage=self.storage,
            shape=shape,
            strides=strides,
            offset=offset,
        )
    
    @property
    def T(self) -> "Tensor":
        """Return a view with the axis order reversed."""
        return self._create_view(
            shape=self.shape[::-1],
            strides=self.strides[::-1],
            offset=self.offset,
        )

    def transpose(self, dim1: int, dim2: int) -> "Tensor":
        """Return a view with two axes swapped."""
        ndim = len(self.shape)

        for name, dim in (("dim1", dim1), ("dim2", dim2)):
            if not isinstance(dim, int) or isinstance(dim, bool):
                raise TypeError(f"{name} must be an integer.")
            if not 0 <= dim < ndim:
                raise IndexError(
                    f"{name}={dim} is out of range for a {ndim}D tensor."
                )

        shape = list(self.shape)
        strides = list(self.strides)

        shape[dim1], shape[dim2] = shape[dim2], shape[dim1]
        strides[dim1], strides[dim2] = strides[dim2], strides[dim1]

        return self._create_view(
            shape=shape,
            strides=strides,
            offset=self.offset,
        )

    def reshape(self, *shape):
        # Normalize input
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            new_shape = tuple(shape[0])
        else:
            new_shape = tuple(shape)

        total_elements = math.prod(self.shape)

        # Validate dimensions
        if any(not isinstance(dim, int) or isinstance(dim, bool)
            for dim in new_shape):
            raise TypeError("Shape dimensions must be integers.")

        inferred_dims = [
            i for i, dim in enumerate(new_shape) if dim == -1
        ]

        if len(inferred_dims) > 1:
            raise ValueError("Only one dimension can be inferred.")

        if any(dim < -1 for dim in new_shape):
            raise ValueError("Shape dimensions must be non-negative.")

        # Infer -1
        if inferred_dims:
            axis = inferred_dims[0]
            known_product = math.prod(
                dim for dim in new_shape if dim != -1
            )

            if known_product == 0 or total_elements % known_product != 0:
                raise ValueError("Cannot infer the requested dimension.")

            inferred = total_elements // known_product
            new_shape = list(new_shape)
            new_shape[axis] = inferred
            new_shape = tuple(new_shape)

        elif math.prod(new_shape) != total_elements:
            raise ValueError(
                "New shape must have the same number of elements."
            )

        # Try to compute strides for a view
        old_shape = self.shape
        old_strides = self.strides
        new_strides = [0] * len(new_shape)

        view_dim = len(new_shape) - 1
        tensor_numel = 1
        view_numel = 1
        chunk_base_stride = old_strides[-1] if old_strides else 1
        can_view = True

        for tensor_dim in range(len(old_shape) - 1, -1, -1):
            tensor_numel *= old_shape[tensor_dim]

            chunk_boundary = (
                tensor_dim == 0
                or (
                    old_shape[tensor_dim - 1] != 1
                    and old_strides[tensor_dim - 1]
                    != tensor_numel * chunk_base_stride
                )
            )

            if chunk_boundary:
                while (
                    view_dim >= 0
                    and (
                        view_numel < tensor_numel
                        or new_shape[view_dim] == 1
                    )
                ):
                    new_strides[view_dim] = view_numel * chunk_base_stride
                    view_numel *= new_shape[view_dim]
                    view_dim -= 1

                if view_numel != tensor_numel:
                    can_view = False
                    break

                if tensor_dim > 0:
                    chunk_base_stride = old_strides[tensor_dim - 1]

                tensor_numel = 1
                view_numel = 1

        if view_dim != -1:
            can_view = False

        if can_view:
            return self._create_view(
                shape=new_shape,
                strides=tuple(new_strides),
                offset=self.offset,
            )

        # If a view is impossible, copy in logical order and reshape
        return self.contiguous().reshape(new_shape)
    
    def flatten(self):
        return self.reshape(math.prod(self.shape))

    def squeeze(self, dim=None):
        if dim is None:
            axes = [
                i for i, size in enumerate(self.shape)
                if size != 1
            ]
        else:
            if not isinstance(dim, int) or isinstance(dim, bool):
                raise TypeError("Dimension must be an integer.")

            if dim < 0:
                dim += len(self.shape)

            if dim < 0 or dim >= len(self.shape):
                raise IndexError("Dimension out of range.")

            if self.shape[dim] != 1:
                return self

            axes = [
                i for i in range(len(self.shape))
                if i != dim
            ]

        new_shape = tuple(self.shape[i] for i in axes)
        new_strides = tuple(self.strides[i] for i in axes)

        return self._create_view(
            shape=new_shape,
            strides=new_strides,
            offset=self.offset,
        )
    
    def unsqueeze(self, dim):
        if not isinstance(dim, int) or isinstance(dim, bool):
            raise TypeError("Dimension must be an integer.")

        ndim = len(self.shape)

        # Normalize negative dimension
        if dim < 0:
            dim += ndim + 1

        if dim < 0 or dim > ndim:
            raise IndexError("Dimension out of range.")

        # Insert new dimension
        new_shape = list(self.shape)
        new_shape.insert(dim, 1)

        # Calculate the new stride
        if dim < ndim:
            new_stride = self.strides[dim] * self.shape[dim]
        else:
            new_stride = 1

        new_strides = list(self.strides)
        new_strides.insert(dim, new_stride)

        return self._create_view(
            shape=tuple(new_shape),
            strides=tuple(new_strides),
            offset=self.offset,
        )
    
    def permute(self, *dims):
        # Support tuple/list input
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])

        ndim = len(self.shape)

        # Validate number of dimensions
        if len(dims) != ndim:
            raise ValueError(
                "Number of dimensions must match tensor dimensions."
            )

        # Validate dimension types
        if any(not isinstance(dim, int) or isinstance(dim, bool)
            for dim in dims):
            raise TypeError("Dimensions must be integers.")

        # Normalize negative dimensions
        dims = tuple(
            dim + ndim if dim < 0 else dim
            for dim in dims
        )

        # Validate dimension range
        if any(dim < 0 or dim >= ndim for dim in dims):
            raise IndexError("Dimension out of range.")

        # Ensure every dimension appears exactly once
        if len(set(dims)) != ndim:
            raise ValueError(
                "Each dimension must appear exactly once."
            )

        # Reorder shape and strides
        new_shape = tuple(self.shape[dim] for dim in dims)
        new_strides = tuple(self.strides[dim] for dim in dims)

        return self._create_view(
            shape=new_shape,
            strides=new_strides,
            offset=self.offset,
        )
 
    def expand(self, *shape):
        # Support tuple/list input
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])

        ndim = len(self.shape)

        # Validate dimensions
        if any(
            not isinstance(dim, int) or isinstance(dim, bool)
            for dim in shape
        ):
            raise TypeError("Shape dimensions must be integers.")

        if len(shape) < ndim:
            raise ValueError(
                "Expanded shape cannot have fewer dimensions."
            )

        if any(dim < -1 for dim in shape):
            raise ValueError(
                "Only -1 is allowed as a negative dimension."
            )

        # Align original shape and strides to the right
        extra_dims = len(shape) - ndim

        old_shape = (1,) * extra_dims + self.shape
        old_strides = (0,) * extra_dims + self.strides

        new_shape = []
        new_strides = []

        for old_size, old_stride, new_size in zip(
            old_shape, old_strides, shape
        ):
            # -1 means keep the original dimension
            if new_size == -1:
                if old_size == 1 and len(new_shape) < extra_dims:
                    raise ValueError(
                        "-1 cannot be used for newly added dimensions."
                    )
                new_size = old_size

            if new_size == old_size:
                new_shape.append(new_size)
                new_strides.append(old_stride)

            elif old_size == 1:
                new_shape.append(new_size)
                new_strides.append(0)

            else:
                raise ValueError(
                    f"Cannot expand dimension from {old_size} to {new_size}."
                )

        return self._create_view(
            shape=tuple(new_shape),
            strides=tuple(new_strides),
            offset=self.offset,
        )

    def repeat(self, *repeats):
        if len(repeats) == 1 and isinstance(repeats[0], (tuple, list)):
            repeats = tuple(repeats[0])

        if len(repeats) != len(self.shape):
            raise ValueError("Number of repeats must match tensor dimensions.")

        if any(
            not isinstance(r, int) or isinstance(r, bool)
            for r in repeats
        ):
            raise TypeError("Repeats must be integers.")

        if any(r < 0 for r in repeats):
            raise ValueError("Repeats must be non-negative.")

        new_shape = tuple(
            size * repeat
            for size, repeat in zip(self.shape, repeats)
        )

        new_data = []

        for output_coord in iter_coordinates(new_shape):
            source_coord = tuple(
                coord % size
                for coord, size in zip(output_coord, self.shape)
            )

            new_data.append(self._get_integer_indexed(source_coord))

        return Tensor(new_data, new_shape)

    def is_contiguous(self) -> bool:
        """Check whether strides match the standard row-major layout."""
        return self.strides == self._compute_contiguous_strides(self.shape)

    def contiguous(self) -> "Tensor":
        """Return a row-major tensor, copying data only when necessary."""
        if self.is_contiguous():
            return self

        new_storage = []

        for coordinates in iter_coordinates(self.shape):
            storage_index = self._storage_index(coordinates)
            new_storage.append(self.storage[storage_index])

        return Tensor(new_storage, self.shape)
    
    def _normalize_slice(
        self,
        item: slice,
        axis: int,
    ) -> tuple[int, int, int]:

        if not isinstance(item, slice):
            raise TypeError("Expected a slice object.")

        if not isinstance(axis, int) or isinstance(axis, bool):
            raise TypeError("Axis must be an integer.")

        if not 0 <= axis < len(self.shape):
            raise IndexError(
                f"Axis {axis} is out of range for a {len(self.shape)}D tensor."
            )

        dim = self.shape[axis]

        start, stop, step = item.indices(dim)

        return start, stop, step
    
    def _get_integer_indexed(
            self,
            indices: tuple[int | slice, ...],
        ) -> Any | "Tensor":
            """Handle indexing expressions containing only integers.

            Complete indexing returns a scalar, while partial indexing
            returns a view over the remaining dimensions.

            Args:
                indices: A tuple of integer indices.

            Returns:
                Any: The selected scalar value.
                Tensor: A view sharing the original storage.
            """
            if not is_integer_indices(indices):
                raise TypeError("Integer indexing requires integer indices.")
            
            storage_index = self._storage_index(
                indices,
                allow_partial=True,
            )

            # Return the underlying value when every dimension is indexed.
            if len(indices) == len(self.shape):
                return self.storage[storage_index]

            # Preserve the dimensions that were not explicitly indexed.
            remaining_shape = self.shape[len(indices):]
            remaining_strides = self.strides[len(indices):]

            return self._create_view(
                shape=remaining_shape,
                strides=remaining_strides,
                offset=storage_index,
            )

    def _get_sliced(
        self,
        indices: tuple[int | slice | None, ...],
    ) -> Any | "Tensor":

        new_shape = []
        new_strides = []
        new_offset = self.offset

        axis = 0

        for item in indices:

            if item is None:
                new_shape.append(1)

                # A new axis has no effect on storage.
                new_strides.append(0)

                continue

            old_stride = self.strides[axis]

            if isinstance(item, int):
                normalized_item = validate_indices(
                    (item,),
                    (self.shape[axis],),
                )[0]

                new_offset += normalized_item * old_stride

            elif isinstance(item, slice):
                start, stop, step = self._normalize_slice(
                    item,
                    axis,
                )

                new_offset += start * old_stride

                new_shape.append(len(range(start, stop, step)))
                new_strides.append(old_stride * step)

            axis += 1

        # Preserve unspecified trailing dimensions.
        for remaining_axis in range(axis, len(self.shape)):
            new_shape.append(self.shape[remaining_axis])
            new_strides.append(self.strides[remaining_axis])

        return self._create_view(
            shape=new_shape,
            strides=new_strides,
            offset=new_offset,
        )
    
    def _set_integer_indexed(
        self,
        indices: tuple[int, ...],
        value: Any,
    ) -> None:
        if len(indices) != len(self.shape):
            raise IndexError("Assignment requires complete indices.")

        storage_index = self._storage_index(indices)
        self.storage[storage_index] = value
        
    def _set_sliced(
        self,
        indices: tuple[int | slice, ...],
        value: Any,
    ) -> None:
        view = self._get_sliced(indices)
        expected_size = math.prod(view.shape)

        if isinstance(value, (int, float, bool)):
            values = [value] * expected_size
        else:
            values = list(value)

            if len(values) != expected_size:
                raise ValueError(
                    f"Expected {expected_size} values, got {len(values)}."
                )

        for i, coordinate in enumerate(iter_coordinates(view.shape)):
            storage_index = view._storage_index(coordinate)
            self.storage[storage_index] = values[i]
        
    def __getitem__(
        self,
        indices: int | slice | tuple[int | slice, ...],
    ) -> Any | "Tensor":
        """Retrieve an element or a view using integer or slice indexing.

        Integer-only indexing follows the existing indexing behavior.
        If at least one slice is provided, indexing is delegated to
        the slicing implementation.

        Args:
            indices: An integer, slice, or tuple containing integers and slices.

        Returns:
            Any: A scalar value when all dimensions are indexed by integers.
            Tensor: A view sharing the original storage otherwise.

        Raises:
            TypeError: If the indexing expression contains unsupported types.
            IndexError: If the number of indices or an integer index is invalid.
            ValueError: If the slice contains an unsupported step.
        """
        indices = prepare_getitem_indices(
            indices,
            len(self.shape),
        )

        # Dispatch to the appropriate indexing implementation.
        if any(isinstance(index, slice) for index in indices):
            return self._get_sliced(indices)

        return self._get_integer_indexed(indices)

    def __setitem__(
        self,
        indices: int | slice | tuple[int | slice | None, ...],
        value: Any,
    ) -> None:
        indices = prepare_setitem_indices(indices, len(self.shape))

        if any(
            isinstance(index, (slice, type(None)))
            for index in indices):
            self._set_sliced(indices, value)
            return

        self._set_integer_indexed(indices, value)

    def __add__(self, other):
        return elementwise(self, other, operator.add)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        return elementwise(self, other, operator.sub)

    def __rsub__(self, other):
        return elementwise(self, other, lambda a, b: operator.sub(b, a))

    def __mul__(self, other):
        return elementwise(self, other, operator.mul)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        return elementwise(self, other, operator.truediv)

    def __rtruediv__(self, other):
        return elementwise(self, other, lambda a, b: operator.truediv(b, a))

    def __pow__(self, other):
        return elementwise(self, other, operator.pow)

    def __rpow__(self, other):
        return elementwise(
            self,
            other,
            lambda exponent, base: operator.pow(base, exponent)
        )

    def __eq__(self, other):
        """Compare tensor elements for equality."""
        return elementwise(self, other, operator.eq)

    def __ne__(self, other):
        """Compare tensor elements for inequality."""
        return elementwise(self, other, operator.ne)

    def __gt__(self, other):
        """Compare tensor elements using greater-than."""
        return elementwise(self, other, operator.gt)

    def __lt__(self, other):
        """Compare tensor elements using less-than."""
        return elementwise(self, other, operator.lt)

    def __ge__(self, other):
        """Compare tensor elements using greater-than-or-equal."""
        return elementwise(self, other, operator.ge)

    def __le__(self, other):
        """Compare tensor elements using less-than-or-equal."""
        return elementwise(self, other, operator.le)

    def __and__(self, other):
        """Apply elementwise logical AND to Boolean tensors."""
        validate_boolean_tensor(self)

        if isinstance(other, type(self)):
            validate_boolean_tensor(other)
        elif not isinstance(other, bool):
            raise TypeError("Logical operations require Boolean tensors.")

        return elementwise(self, other, operator.and_)

    def __rand__(self, other):
        return self.__and__(other)

    def __or__(self, other):
        """Apply elementwise logical OR to Boolean tensors."""
        validate_boolean_tensor(self)

        if isinstance(other, type(self)):
            validate_boolean_tensor(other)
        elif not isinstance(other, bool):
            raise TypeError("Logical operations require Boolean tensors.")

        return elementwise(self, other, operator.or_)

    def __ror__(self, other):
        return self.__or__(other)

    def __invert__(self):
        """Perform element-wise logical NOT."""

        validate_boolean_tensor(self)

        return unary_elementwise(self, operator.not_)

    def __abs__(self):
        return unary_elementwise(self, abs)

    def __neg__(self):
        return unary_elementwise(self, operator.neg)

def concatenate(tensors, dim=0):
    """
    Concatenate a sequence of tensors along a specified dimension.

    Args:
        tensors (list or tuple of Tensor): The tensors to concatenate. All must have the same shape except in the concatenation dimension.
        dim (int, optional): The dimension along which to concatenate. Defaults to 0.

    Returns:
        Tensor: A new tensor resulting from concatenation along the specified dimension.

    Raises:
        TypeError: If input types are incorrect.
        ValueError: If tensor shapes are incompatible or input is empty.
        IndexError: If the specified dimension is out of range.
    """
    # Validate input
    if not isinstance(tensors, (tuple, list)):
        raise TypeError("Tensors must be a tuple or list.")

    if len(tensors) == 0:
        raise ValueError("At least one tensor is required.")

    if any(not isinstance(t, Tensor) for t in tensors):
        raise TypeError("All elements must be Tensor instances.")

    # Validate dimensions
    ndim = len(tensors[0].shape)

    if ndim == 0:
        raise ValueError("Cannot concatenate scalar tensors.")

    if not isinstance(dim, int) or isinstance(dim, bool):
        raise TypeError("Dimension must be an integer.")

    if dim < 0:
        dim += ndim

    if dim < 0 or dim >= ndim:
        raise IndexError("Dimension out of range.")

    # Validate shapes
    reference_shape = tensors[0].shape

    for tensor in tensors[1:]:
        if len(tensor.shape) != ndim:
            raise ValueError("All tensors must have the same number of dimensions.")

        for i in range(ndim):
            if i == dim:
                continue

            if tensor.shape[i] != reference_shape[i]:
                raise ValueError(
                    "All dimensions except the concatenation dimension "
                    "must have the same size."
                )

    # Calculate output shape
    new_shape = list(reference_shape)

    new_shape[dim] = sum(
        tensor.shape[dim] for tensor in tensors
    )

    new_shape = tuple(new_shape)

    # Calculate output data
    new_data = []

    for output_coord in iter_coordinates(new_shape):

        dim_index = output_coord[dim]

        for tensor in tensors:

            if dim_index < tensor.shape[dim]:

                source_coord = list(output_coord)
                source_coord[dim] = dim_index

                value = tensor._get_integer_indexed(
                    tuple(source_coord)
                )

                new_data.append(value)
                break

            dim_index -= tensor.shape[dim]

    return Tensor(new_data, new_shape)

def stack(tensors, dim=0):
    # Validate input
    if not isinstance(tensors, (tuple, list)):
        raise TypeError("Tensors must be a tuple or list.")

    if len(tensors) == 0:
        raise ValueError("At least one tensor is required.")

    if any(not isinstance(t, Tensor) for t in tensors):
        raise TypeError("All elements must be Tensor instances.")

    # Validate shapes
    reference_shape = tensors[0].shape
    ndim = len(reference_shape)

    for tensor in tensors[1:]:
        if tensor.shape != reference_shape:
            raise ValueError(
                "All tensors must have the same shape."
            )

    # Validate dimension
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise TypeError("Dimension must be an integer.")

    if dim < 0:
        dim += ndim + 1

    if dim < 0 or dim > ndim:
        raise IndexError("Dimension out of range.")

    # Add a new dimension to each tensor
    expanded = [
        tensor.unsqueeze(dim)
        for tensor in tensors
    ]

    # Concatenate along the new dimension
    return concatenate(expanded, dim=dim)

def split(tensor, split_size_or_sections, dim=0):
    # Validate tensor
    if not isinstance(tensor, Tensor):
        raise TypeError("Input must be a Tensor.")

    ndim = len(tensor.shape)

    if ndim == 0:
        raise ValueError("Cannot split a scalar tensor.")

    # Validate dimension
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise TypeError("Dimension must be an integer.")

    if dim < 0:
        dim += ndim

    if dim < 0 or dim >= ndim:
        raise IndexError("Dimension out of range.")

    dim_size = tensor.shape[dim]

    # Determine section sizes
    if isinstance(split_size_or_sections, int) and not isinstance(
        split_size_or_sections, bool
    ):
        split_size = split_size_or_sections

        if split_size <= 0:
            raise ValueError("Split size must be positive.")

        sizes = []

        start = 0

        while start < dim_size:
            current_size = min(split_size, dim_size - start)
            sizes.append(current_size)
            start += current_size

    elif isinstance(split_size_or_sections, (tuple, list)):
        sizes = list(split_size_or_sections)

        if any(
            not isinstance(size, int) or isinstance(size, bool)
            for size in sizes
        ):
            raise TypeError("All section sizes must be integers.")

        if any(size < 0 for size in sizes):
            raise ValueError("Section sizes cannot be negative.")

        if sum(sizes) != dim_size:
            raise ValueError(
                "Sum of section sizes must equal the dimension size."
            )

    else:
        raise TypeError(
            "Split size must be an integer, tuple, or list."
        )

    # Create tensor views
    parts = []
    start = 0

    for size in sizes:
        indices = [slice(None)] * ndim
        indices[dim] = slice(start, start + size)

        part = tensor[tuple(indices)]
        parts.append(part)

        start += size

    return tuple(parts)

def chunk(tensor, chunks, dim=0):
    # Validate tensor
    if not isinstance(tensor, Tensor):
        raise TypeError("Input must be a Tensor.")

    ndim = len(tensor.shape)

    if ndim == 0:
        raise ValueError("Cannot chunk a scalar tensor.")

    # Validate chunks
    if not isinstance(chunks, int) or isinstance(chunks, bool):
        raise TypeError("Chunks must be an integer.")

    if chunks <= 0:
        raise ValueError("Chunks must be positive.")

    # Validate dimension
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise TypeError("Dimension must be an integer.")

    if dim < 0:
        dim += ndim

    if dim < 0 or dim >= ndim:
        raise IndexError("Dimension out of range.")

    dim_size = tensor.shape[dim]

    # Handle empty dimension
    if dim_size == 0:
        return (tensor,)

    # Calculate chunk size
    chunk_size = (dim_size + chunks - 1) // chunks

    # Reuse split
    return split(tensor, chunk_size, dim=dim)