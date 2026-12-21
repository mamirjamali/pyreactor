# pyreactor

A lightweight Tensor library built from scratch in Python, inspired by PyTorch.

The project focuses on understanding Tensor internals, memory management, numerical operations, and deep learning fundamentals through hands-on implementation.

## Features

- Tensor creation and flat storage
- Shape, strides, and offset management
- Indexing and slicing
- Tensor views and shared storage
- Transpose and permute
- Reshape and flatten
- Squeeze and unsqueeze
- Expand and repeat
- Concatenate and stack
- Split and chunk
- Element-wise arithmetic operations
- Broadcasting

## Project Structure

```text
pyreactor/
├── tensor.py
├── helper/
│   ├── iteration.py
│   ├── broadcasting.py
│   ├── validation.py
│   └── reduction.py
├── operations/
│   ├── elementwise.py
│   └── unary_elementwise.py
└── math/
    ├── __init__.py
    └── functions.py

tests/
└── test_*.py
```

## Usage

```python
from pyreactor.tensor import Tensor, concatenate, stack

a = Tensor([1, 2, 3, 4], (2, 2))
b = Tensor([5, 6, 7, 8], (2, 2))

print(a + b)
print(a.transpose(0, 1))
print(a.reshape(4))
```

## Running Tests

```bash
set PYTHONPATH=src && python -m pytest -v
```

## Roadmap

- Broadcasting
- Comparison and logical operations
- Mathematical operations
- Reduction operations
- Matrix multiplication
- Automatic differentiation (Autograd)
- Neural network modules
- Optimizers and training engine
- CPU and GPU execution

## License

MIT
