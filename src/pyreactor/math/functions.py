import math as python_math

from pyreactor.operations.unary_elementwise import unary_elementwise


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