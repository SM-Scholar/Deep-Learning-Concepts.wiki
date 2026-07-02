—— Personal Exploration Note
## I. The Essence of Backpropagation – Computational Graphs and the Chain Rule
As a freshman, when I saw the example code below for "applying the PyTorch model framework for automatic differentiation (AD)", I was initially confused by its AD method:  
① `y` is a concrete value 28. If we only know a specific function value, differentiation is impossible. So how does PyTorch obtain the gradient of `y` with respect to `x`?  
② What operations does `y.backward()` actually involve?  
This confusion drove me to dig into the underlying mechanics.
```python
x = torch.arange( 4.0, requires_grad = True )
y = 2 * torch.dot( x, x )
y
```
<details open>
  <summary>🖥️ Output</summary>
> tensor(28., grad_fn=<MulBackward0>)
</details>

```python
y.backward()
x.grad
```

<details open>
  <summary>🖥️ Output</summary>
> tensor([ 0.,  4.,  8., 12.])
</details>

When consulting the literature, I came across two key sentences:  
"The system builds a **_computational graph_** to track which data, combined through which operations, produced the output."  
"**_Backpropagate_** means to trace through the entire computational graph, filling in partial derivatives with respect to every parameter."

Combining my knowledge of partial derivatives of multivariate composite functions from calculus, I realized that a multivariate composite function can be represented by a hierarchical graph that captures its nested structure. This graph is built from the bottom-layer independent variables, passing through a series of mappings to form the top-level function. **_The process of applying the chain rule to compute partial derivatives is precisely the reverse of the construction process_**: starting from the top-level function and progressively decomposing it down to the bottom-layer independent variables – this exactly corresponds to "**_backpropagation_**". In mathematics, the independent variables are exactly the initial parameter vectors in machine learning.

Below is my handwritten derivation of the chain rule / backpropagation corresponding to the example code:

![](https://cdn.luogu.com.cn/upload/image_hosting/pe9l7380.png)
