# Code examples

This is a page collecting examples of the kinds of situations we'd like to be able to type-check. The sky's the limit - this is meant to illustrate what our fantasy type system would look like, so don't hold back!

## Argument annotation

Tensor arguments should be self-documenting:
```python
def foo(actions: Tensor[Time, Batch, 10]):
  ...
```
This should at the very least be possible without a syntax error. Ideally, we would also check:
* That `actions` really is rank 3
* That the third dimension really is size 10
* That the first and second dimensions have sizes corresponding to `Time` and `Batch`, if we do decide that symbols should represent values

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

## Functions generic in shapes

It should be possible to annotate arguments with arbitrary leading shapes:

```python
def foo(x: Tensor[..., Height, Width, Channels]):
  ...
x: Tensor[Batch, Height, Width, Channels]
foo(x)  # Valid
y: Tensor[Time, Batch, Height, Width, Channels]
foo(y)  # Also valid
```