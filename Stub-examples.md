# Stub examples

This page collects examples of the kinds of stubs we'd like to be able to write with the ideal tensor type-checking system.

## Reduction

```python
def reduce_sum(x: Tensor[A, B], axis: Literal[0]) -> Tensor[B]: ...
def reduce_sum(x: Tensor[A, B], axis: Literal[1]) -> Tensor[A]: ...
```