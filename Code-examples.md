# Code examples

This is a page collecting examples of the kinds of situations we'd like to be able to type-check. The sky's the limit - this is meant to illustrate what our fantasy type system would look like, so don't hold back!

## Argument annotation

Tensor arguments should be self-documenting:
```python
def foo(actions: Tensor[Time, Batch, 10]):
  ...
```
This should at the very least be possible without a syntax error. As a stretch goal, we would check:
* That `frames` really is rank 5
* That the third dimension really is size 10
* (That the first and second dimensions have sizes corresponding to `Time` and `Batch`, if we do decide that symbols should represent values)

## Dimension ordering

The following should be possible, but should _not_ type-check:
```python
def sample_batch() -> Tensor[Time, Batch]:
  ...
def train_batch(x: Tensor[Batch, Time]):
  ...
x = sample_batch()
train_batch(x)
```