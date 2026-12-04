# Tensor Operations

`affon:ops` is the shared operation vocabulary for Affon tensors. The same
function name works in two places:

- Inside a [Program](./compute.md), a **formal tensor** makes the call append a
  node to the computation graph.
- Outside a Program, an **evaluated tensor** makes the call run immediately in
  the tensor's Session.

The operand decides the mode. Formal and evaluated tensors cannot be mixed in
one call, and every evaluated operand must belong to the same Session.

> Immediate calls are computation only. They do not record gradients. Use a
> Program when the result must be differentiated, optimized, inspected, or run
> repeatedly.

## The two modes

| Operand | Result | Gradient |
| --- | --- | --- |
| `FormalTensor` | a new graph node | recorded by the Program |
| `Tensor` | a new evaluated tensor | not recorded |

The operation names, shape checks, and math below are the same in both modes.

## Read a shape first

`...` means any number of leading dimensions. Those dimensions are usually
**parallel**: the same small operation runs independently at every position.

```text
[..., M, K]   two operation dimensions, plus any parallel dimensions
[M, N]        a matrix
[1]           the result of a whole reduction or loss
```

Mark each axis before reading the formula:

| Role | Meaning | Typical axes |
| --- | --- | --- |
| parallel | independent work, one rule invocation per position | batch, time, head |
| operation | participates directly in the scalar or matrix rule | `M`, `K`, `N` |
| reduced | is summarized away | the axis passed to `sum` |
| produced | is created by the operation | the class axis from `one_hot` |

> Find the operation dimensions. Everything else is parallel.

For example, `matmul` on `[B, T, M, K]` and `[B, T, K, N]` runs one matrix
product for each `(batch, time)` pair.

## Broadcasting

![Right-aligned broadcasting of a 2 by 3 matrix with a length-3 vector](./diagrams/ops-broadcast.svg)

*Each `b` value is reused down its column. A missing leading axis behaves like
size one.*

Binary elementwise operations align shapes from the right. For each trailing
axis, the output size is:

$$
s_d =
\begin{cases}
a_d & a_d = b_d,\\
b_d & a_d = 1,\\
a_d & b_d = 1,\\
\text{error} & \text{otherwise}.
\end{cases}
$$

Examples:

$$
\begin{aligned}
[2,3] + [3]     &\to [2,3],\\
[2,1] + [1,4]   &\to [2,4],\\
[2,3] + [4,3]   &\to \text{error}.
\end{aligned}
$$

Comparisons follow the same shape rule but return an `i64` mask:

$$
\operatorname{eq}(a,b)_i =
\begin{cases}
1 & a_i=b_i,\\
0 & a_i\ne b_i.
\end{cases}
$$

The other comparisons are the same pattern with $<$, $>$, or a scalar
threshold.

## Matmul and dot

![Matmul: row i of A dotted with column j of B produces one cell of C](./diagrams/ops-matmul.svg)

*The highlighted row of `A` and column of `B` produce one cell of `C`. The
leading axes run in parallel.*

For matrices and batched matrices:

$$
C[\ldots,i,j] = \sum_{k=0}^{K-1} A[\ldots,i,k]\,B[\ldots,k,j].
$$

The shape rule is:

$$
[\ldots,M,K] \times [\ldots,K,N] \to [\ldots,M,N].
$$

Both operands must have rank at least two. Their contracting $K$ dimensions
must match, while the leading dimensions broadcast. `dot` is the vector form:

$$
\operatorname{dot}(a,b) = \sum_i a_i b_i.
$$

## Reductions

![Reducing axis 1 of a 2 by 3 by 4 tensor produces a 2 by 4 result](./diagrams/ops-reduction.svg)

*Each batch reduces independently. Axis 1 has three time steps; summing them
produces one output row per batch. Axis 0 (batch) and axis 2 (feature) remain.*

For a reduction over one axis $r$:

$$
\operatorname{reduce}(x)_{p} = \bigoplus_{q \in r} x_{p,q},
$$

where $\bigoplus$ is the operation's rule: sum, mean, minimum, maximum,
variance, standard deviation, `argmin`, or `argmax`.

Reducing axis $a$ removes that axis from the shape:

$$
(s_0,\ldots,s_{a-1},s_a,s_{a+1},\ldots,s_{n-1})
\to
(s_0,\ldots,s_{a-1},s_{a+1},\ldots,s_{n-1}).
$$

The other axes keep their order. To compute one output value, fix all the
remaining coordinates and loop over the reduced coordinate:

```text
x: [B=2, T=3, D=4]
sum(axis=1)

out[b, d] = x[b, 0, d] + x[b, 1, d] + x[b, 2, d]
out: [B=2, D=4]
```

To reduce axis 0 instead, keep the time and feature coordinates fixed and sum
over the batch coordinate:

```text
x: [B=2, T=3, D=4]
sum(axis=0)

out[t, d] = x[0, t, d] + x[1, t, d]
out: [T=3, D=4]
```

![Reducing axis 0 sums matching cells across the two batches, producing one 3 by 4 result](./diagrams/ops-reduction-axis0.svg)

*Axis 0 disappears. For each `(t, d)` position, the two batch values are
added into one output value; the time and feature axes remain.*

### Reading high-rank reductions

You do not need to picture a four- or five-dimensional block. Pick one output
position. Its coordinates fix every axis except the reduced one, leaving a
single line of values. That line is called a **fiber**. The reduction turns
that fiber into one value.

![A high-rank reduction fixes all coordinates except the reduced axis, then sums that one fiber](./diagrams/ops-reduction-fiber.svg)

*A rank-4 tensor is shown as axis slots plus one fiber. The other coordinates
choose the fiber; only the reduced coordinate changes inside the sum.*

For $x$ with shape $[B,T,H,D]$:

$$
out[b,t,d] = \sum_{h=0}^{H-1} x[b,t,h,d],
\qquad
[B,T,H,D] \to [B,T,D].
$$

The axis number names a position, not a permanent dimension. After axis 2 is
removed, the old axis 3, $D$, becomes output axis 2. It moves left but keeps
its meaning. The same rule works at any rank; for example,
$[N,B,T,H,D]$ reduced over axis 3 becomes $[N,B,T,D]$.

For a `[2, 3]` matrix:

```text
x = [[1, 2, 3],
     [4, 5, 6]]

sum(axis=0) -> [5, 7, 9]    shape [3]
sum(axis=1) -> [6, 15]      shape [2]
```

The remaining axes keep their relative order. The reduced axis is removed, and
the remaining sizes are compacted into the new output shape:

| Input | Reduction | Output |
| --- | --- | --- |
| $[2,3,4]$ | `sum(axis=0)` | $[3,4]$ |
| $[2,3,4]$ | `sum(axis=1)` | $[2,4]$ |
| $[2,3,4]$ | `sum(axis=2)` | $[2,3]$ |
| $[2,3,4]$ | `sum()` | $[1]$ |

| Operation | Rule over $N$ values |
| --- | --- |
| `sum` | $\sum_i x_i$ |
| `mean` | $\frac{1}{N}\sum_i x_i$ |
| `min`, `max` | smallest or largest value |
| `variance` | $\frac{1}{N}\sum_i x_i^2-\mu^2$ |
| `std` | $\sqrt{\operatorname{variance}}$ |
| `argmin`, `argmax` | zero-based `i64` index of the extreme value |

Variance and standard deviation use the population denominator $N$.

With `axis` omitted and `keep_dims: false`, a whole tensor reduces to `[1]`.
With `keep_dims: true`, the input rank is kept and every dimension becomes
size one:

$$
[2,3,4] \xrightarrow{\ \operatorname{sum}(\text{axis}=1,\ \text{keep\_dims}=\text{true})\ } [2,1,4].
$$

`reduce_to_shape` reverses broadcasting. It sums the axes that are missing from
the target or that are size one in the target:

$$
[2,3,4] \to [3,4] \quad\text{(sum axis 0)},\qquad
[2,3,4] \to [2,1,4] \quad\text{(sum axis 1)}.
$$

Normalization is different: `softmax`, `layer_norm`, and `rms_norm` use
reductions internally, but they write the result back to the **same shape**.
They do not remove an axis.

## Normalization

![LayerNorm and RMSNorm normalize a suffix: axis 2 gives one group per row, axis 1 gives one group per batch](./diagrams/ops-normalization.svg)

*`axis` is the start of the normalized block, not one isolated axis.*

For a normalization group with values $x_i$:

$$
\operatorname{LayerNorm}(x)_i =
\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}},
\qquad
\mu = \operatorname{mean}(x_i),
\quad
\sigma^2 = \operatorname{mean}\bigl((x_i-\mu)^2\bigr).
$$

$$
\operatorname{RMSNorm}(x)_i =
\frac{x_i}{\sqrt{\operatorname{mean}(x_i^2)+\epsilon}}.
$$

Both operations normalize the suffix that starts at `axis`:

$$
\begin{aligned}
x &: [B,T,D],\\
\operatorname{layer\_norm}(x,2) &: \text{one group per } D\text{ vector},\\
\operatorname{layer\_norm}(x,1) &: \text{one group per } T\times D\text{ block}.
\end{aligned}
$$

The default $\epsilon$ is $10^{-5}$ and must be positive.

Softmax and log-softmax keep the shape and normalize one axis:

$$
\operatorname{softmax}(x)_i =
\frac{\exp(x_i-\max_j x_j)}
     {\sum_j \exp(x_j-\max_j x_j)},
$$

$$
\operatorname{log\_softmax}(x)_i =
(x_i-\max_j x_j) - \log\sum_j \exp(x_j-\max_j x_j).
$$

The max shift is for numerical stability; it does not change the result.

## Elementwise activations

These activations are elementwise. Every output element depends only on the
input element at the same position:

$$
y_i = f(x_i) \quad \text{for every element } i.
$$

They keep the input shape and have no axis parameter. Sigmoid, SiLU, tanh, erf,
and GELU need floating-point values. ReLU also works on integer values.

`softmax` is activation-like, but it is not elementwise: it normalizes across
an axis. It is documented under [Normalization](#normalization).

| Operation | Formula |
| --- | --- |
| `relu` | $\max(x,0)$ |
| `sigmoid` | $\sigma(x)=\dfrac{1}{1+e^{-x}}$ |
| `silu` | $x\,\sigma(x)$ |
| `tanh` | $\dfrac{e^{2x}-1}{e^{2x}+1}$ |
| `erf` | standard error function |
| `gelu` | $\tfrac12 x\left(1+\tanh\left(\sqrt{\tfrac{2}{\pi}}\left(x+0.044715x^3\right)\right)\right)$ |

Affon uses the tanh approximation for GELU, not the erf form.

## Elementwise math

| Operation | Rule |
| --- | --- |
| `add` | $z=a+b$ |
| `sub` | $z=a-b$ |
| `mul` | $z=a\cdot b$ |
| `div` | $z=a/b$ |
| `neg` | $z=-x$ |
| `abs` | $z=\lvert x\rvert$ |
| `exp` | $z=e^x$ |
| `log` | $z=\ln x$ |
| `sqrt` | $z=\sqrt{x}$ |
| `square` | $z=x^2$ |
| `sign` | $z=-1,0,\text{ or }1$ |
| `clamp` | $z=\min(\max(x,\text{low}),\text{high})$ |
| `sin`, `cos` | radians |

Unsigned 32-bit arithmetic wraps at 32 bits. Division by zero and signed
integer overflow are rejected where the backend checks them.

## Selection and ranking

![Selection with masks and top-k ranking](./diagrams/ops-selection.svg)

*Masks choose values elementwise. `topk` selects the largest or smallest values
along one axis and returns their source positions.*

| Operation | Rule |
| --- | --- |
| `where(c,a,b)` | $a$ where $c\ne0$, otherwise $b$ |
| `masked_fill(x,m,v)` | $v$ where $m\ne0$, otherwise $x$ |
| `topk(x,k,axis,largest,sorted)` | `[values, indices]`; the selected axis becomes $k$ |

The argument order follows the verb. `masked_fill` modifies its subject `x`,
so `x` comes first. `where` is a selector and follows the common
`where(condition, a, b)` order, so the condition comes first.

`condition` is not a separate boolean type. It is an `i64` mask tensor: zero is
false and any non-zero value is true. It can be a full matrix, a row, or any
shape that broadcasts to the values. `masked_fill` follows the same mask rule.
In `masked_fill(x, mask, v)`, `v` is a finite JavaScript number, not a tensor.
It is written into every selected position.

`where` and `masked_fill` use broadcast-compatible `i64` masks. `topk` currently
accepts rank-two and rank-three inputs. It returns values first and `i64`
indices second, and both have the same reduced-axis shape. The defaults are
`axis = -1`, `largest = true`, and `sorted = true`. Set `largest: false` to
select the smallest values instead.

## Indexing and accumulation

![Indexing with embedding, one-hot, gather, and scatter-add](./diagrams/ops-indexing.svg)

*`embedding` and `index_select` gather rows. `gather` reads one position per
output element. `one_hot` turns an index into an indicator row. `scatter_add`
writes updates back and accumulates duplicate indices.*

| Operation | Shape rule |
| --- | --- |
| `embedding(table,ids)` | $[V,D] + [\ldots] \to [\ldots,D]$ |
| `index_select(x,axis,ids)` | resizes `axis` to `len(ids)`; `ids` is one-dimensional |
| `gather(x,axis,ids)` | result shape equals `ids.shape`; `ids` has the input rank |
| `one_hot(ids,C)` | $[\ldots] \to [\ldots,C]$, `f32` |
| `scatter_add(base,ids,updates,axis)` | `base.shape`; duplicate indices accumulate |

All index values are `i64` and are bounds-checked. In `gather` and
`scatter_add`, dimensions other than the selected axis must match the index
and update tensors.

## Shape and layout

| Operation | Shape rule |
| --- | --- |
| `reshape(x,shape)` | same element count, new grouping |
| `contiguous(x)` | same shape, row-major materialization |
| `transpose(x,perm?)` | reordered axes; omit `perm` to reverse |
| `permute(x,axes)` | explicit axis order |
| `cast(x,dtype)` | same shape, new dtype |
| `slice(x,ranges)` | half-open `[start,stop)` with positive step |
| `squeeze(x,axis?)` | remove one or all size-one axes |
| `unsqueeze(x,axis,name?)` | insert a size-one axis |
| `cat(values,axis)` | join an existing axis |
| `stack(values,axis)` | insert a new axis of length `values.length` |

`reshape`, `transpose`, `permute`, `slice`, `squeeze`, and `unsqueeze` can
produce views. `contiguous` materializes a dense row-major copy when a later
operation needs that layout.

## Losses

Every loss returns a one-element tensor `[1]`.

$$
\operatorname{MSE}(p,t) = \operatorname{mean}\bigl((p-t)^2\bigr)
$$

$$
\operatorname{MAE}(p,t) = \operatorname{mean}\bigl(\lvert p-t\rvert\bigr)
$$

$$
\operatorname{BCE}(p,t) =
-\operatorname{mean}\bigl(t\ln(p+\epsilon)+(1-t)\ln(1-p+\epsilon)\bigr)
$$

For `binary_cross_entropy`, $\epsilon=10^{-7}$ for `f32` and $10^{-15}$ for
other dtypes.

$$
\operatorname{BCEWithLogits}(z,t) =
\operatorname{mean}\bigl(\operatorname{relu}(z)-zt+\ln(1+e^{-\lvert z\rvert})\bigr)
$$

For indexed class labels:

$$
\operatorname{cross\_entropy}(z,y) =
-\operatorname{mean}\bigl(\ln\operatorname{softmax}(z)_y\bigr).
$$

For dense targets:

$$
\operatorname{dense\_cross\_entropy}(z,t) =
-\operatorname{mean}\sum_c t_c\ln\operatorname{softmax}(z)_c.
$$

`log_softmax_nll` returns the same dense value as `dense_cross_entropy`.
`cross_entropy` takes `i64` labels. For logits $[B,T,C]$, labels have shape
$[B,T]$.

The dense losses have a non-standard three-dimensional layout:

$$
\text{2D: }[R,C],\qquad
\text{3D: }[B,C,S].
$$

The class axis is the second axis in both cases. For 3D inputs, Affon
transposes to $[B,S,C]$ internally before taking the mean. Put the class axis
second, not last.

## Quantized matmul

![Packing eight 4-bit weights into one U32 word, least significant bits first](./diagrams/ops-quantized.svg)

*A 32-bit word holds $32/b$ values. The example uses $b=4$, so one word holds
eight values.*

Let $b\in\{2,4,8\}$, let $L=32/b$ be the number of values in one word, and
let $g$ be the group size. The quantized weight is decoded from the packed
word:

$$
\tilde w_{n,k} =
\left\lfloor
\frac{P_{n,\lfloor k/L\rfloor}}
     {2^{b\,(k\bmod L)}}
\right\rfloor
\bmod 2^b.
$$

The affine weight and output are:

$$
W_{n,k} =
s_{n,\lfloor k/g\rfloor}\,\tilde w_{n,k}
+\beta_{n,\lfloor k/g\rfloor},
$$

$$
Y_{m,n} = \sum_k X_{m,k} W_{n,k}.
$$

Shapes:

$$
\begin{aligned}
X &: [M,K] && \text{f32 or bf16},\\
P &: [N,Kb/32] && \text{u32},\\
s,\beta &: [N,K/g] && \text{f32 or bf16},\\
Y &: [M,N] && \text{f32}.
\end{aligned}
$$

$K$ must divide into complete words and complete groups. Decoding and
accumulation use `f32`. CUDA does not currently support this operation.

## Operation map

| Group | Operations |
| --- | --- |
| Arithmetic | `add`, `sub`, `mul`, `div` |
| Comparisons | `eq`, `lt`, `gt`, `gt_scalar` |
| Unary math | `neg`, `abs`, `exp`, `log`, `sqrt`, `square`, `sign`, `clamp`, `sin`, `cos` |
| Elementwise activations | `relu`, `sigmoid`, `silu`, `tanh`, `erf`, `gelu` |
| Linear algebra | `dot`, `matmul`, `quantized_matmul` |
| Reductions | `sum`, `mean`, `min`, `max`, `variance`, `std`, `argmin`, `argmax`, `reduce_to_shape` |
| Normalization | `softmax`, `log_softmax`, `rms_norm`, `layer_norm` |
| Losses | `cross_entropy`, `dense_cross_entropy`, `log_softmax_nll`, `mean_squared_error`, `mean_absolute_error`, `binary_cross_entropy`, `binary_cross_entropy_with_logits` |
| Selection | `where`, `masked_fill`, `topk` |
| Indexing | `embedding`, `index_select`, `gather`, `one_hot`, `scatter_add` |
| Shape and layout | `reshape`, `contiguous`, `transpose`, `permute`, `cast`, `slice`, `squeeze`, `unsqueeze` |
| Joining | `cat`, `stack` |

## Worked example

This Program projects three input features into four class scores, then turns
each row into a probability distribution:

```ts
import { Session, Tensor, program } from "affon:core"
import { matmul, softmax } from "affon:ops"

const classifier = program("classifier", p => {
  const x = p.argument("x", Tensor.f32([2, 3]))
  const weight = p.parameter("weight", Tensor.f32([3, 4]), {
    initializer: { kind: "ones" },
  })

  return softmax(matmul(x, weight), 1)
})

const session = new Session({ device: "cpu" })
const state = session.initialize(classifier, { seed: 1 })
const x = session.tensor([[1, 2, 3], [4, 5, 6]])
const probabilities = session.compile(classifier).run({ x }, state)

console.log(probabilities.shape)      // [2, 4]
console.log(probabilities.to_array()) // each row sums to 1
```

For a one-off calculation, use evaluated tensors directly:

```ts
import { Tensor } from "affon:core"
import { softmax } from "affon:ops"

const scores = Tensor.from([[1, 2, 3]])
const probabilities = softmax(scores, 1)

console.log(probabilities.to_array()) // [[0.09, 0.24, 0.67]]
```

## Common mistakes

- **Broadcasting is right-aligned.** `[2,3]` and `[3]` work. `[2,3]` and
  `[2]` do not.
- **Whole reductions return `[1]`.** Do not expect a rank-zero scalar.
- **`layer_norm` and `rms_norm` use a suffix.** `axis` selects everything from
  that position to the end.
- **The dense-loss class axis is not last.** For 3D logits, use
  `[batch, classes, spatial]`.
- **Softmax needs the class axis.** For `[rows, classes]`, use `axis=1` to
  normalize each row.
- **Immediate calls do not build a gradient tape.** Use a Program when the
  result must be differentiated.
- **Tensors must share a Session.** Immediate operations reject operands from
  different Sessions.
- **Comparisons return masks.** `eq`, `lt`, `gt`, and `gt_scalar` produce
  `i64` values suitable for `where` and `masked_fill`.
- **Top-k has a rank limit.** It currently accepts rank-two and rank-three
  inputs.
- **Quantized packing uses whole words.** A word holds $32/b$ values, and $K$
  must divide evenly by the word capacity and `group_size`.

## See also

- [Compute Programs](./compute.md) for Programs, Sessions, differentiation,
  and execution.
- [Backend Support](./backend-support.md) for dtype and device coverage.
- [Quantized Inference](./quantized-inference.md) for implementation details
  and benchmarks.
- [Python to AFFON](../getting-started/python-to-affon.md) for side-by-side
  naming with NumPy and PyTorch.
