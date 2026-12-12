
from pyreactor.operations.elementwise import elementwise


def binary_elementwise(tensor, other, operation):
    return elementwise(tensor, other, operation)
