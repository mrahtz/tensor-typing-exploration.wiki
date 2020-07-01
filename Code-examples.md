# Code examples

This is a page collecting examples of the kinds of situations we'd like to be able to type-check. The sky's the limit - this is meant to illustrate what our fantasy type system would look like, so don't hold back!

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