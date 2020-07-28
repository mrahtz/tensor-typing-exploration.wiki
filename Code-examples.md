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

## Shapes within functions

It should be possible to annotates shapes of variables within functions:

```python
output: Tensor[64, 64, 3] = make_model()
```

This should not be just a cast; this should check that the return of `make_model` really is rank 3, with exactly these dimensions.

## Repeat

We should be able to verify operations that change shapes without changing the semantic meaning of each axis, e.g. repeat:

```python
a = np.zeros((64, 64, 3))
# Looks reasonable. Totally wrong. The shape is actually (24576,).
b: Tensor[128, 64, 3] = np.repeat(a, repeats=2)
```

# Symbol binding

When we say that a shape is `[Batch]`, should `Batch` bind to a literal (e.g. 64)? Or should it only represent a type?

## Symbols bound to literals

In some cases, it would be great to have symbols that stood for actual literals.

Example 1: convnets
```python
def foo(x: Tensor[Batch, Height, Width, Channels):
  y: Tensor[Batch, Height-2, Width-2, 2] = conv2d(x, filters=2, kernel_size=3)
  return y
```

Example 2: annotations within functions
```python
# We want to make sure these two are _exactly_ the same shapes...
x: Tensor[Height, Width] = get_foo()
y: Tensor[Height, Width] = get_foo()
# ...so we can element-wise add them without issue
z = x + y
```

## Symbols as types

In other cases, though, it's more natural to think of symbols as representing types.

Example 1:
```python
# First dimension is a batch-like type
def calculate_loss(x: Tensor[Batch, 10]):
  ...

train_batch: Tensor[64, 10]
calculate_loss(train_batch)  # Valid
test_batch: Tensor[128, 10]
calculate_loss(test_batch)  # Also valid
```

Example 2:
```python
def transform(x: Tensor[Batch, 10]):
  ...

x: Tensor[32, 10]
transform(x)  # Valid
y: Tensor[32, 64, 10]
# Calls transform with leading dimension 32 * 64
# See https://sonnet.readthedocs.io/en/latest/api.html#batchapply
BatchApply(transform, y)  # Also valid
```