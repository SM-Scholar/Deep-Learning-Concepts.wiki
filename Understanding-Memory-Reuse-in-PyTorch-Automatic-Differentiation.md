—— Personal Research Note
> [!NOTE]
> ### Abstract
>
> This note presents an experimental investigation into how PyTorch reuses gradient memory ( `x.grad` ) across multiple `backward()` calls rather than reallocating it each time, with implications for large-scale training efficiency. Additionally, its design motivations and potential directions for improvement are explored.

## Key Findings

1. **Gradient memory is allocated once.**  
   The first `backward()` call allocates memory for `x.grad`; subsequent calls reuse the same memory without reallocation.

2. **`zero_()` resets values, not memory.**  
   `x.grad.zero_()` sets all elements to zero but keeps the underlying storage intact. The memory address (`id(x.grad)`) remains unchanged before and after the call.

3. **Computational graphs are traced dynamically.**  
   Control flows (e.g., `if`, `for`) build subgraphs only for executed branches. Unreached branches are never recorded, avoiding the memory explosion of full symbolic expansion.

4. **Design Principle: performance matters.**  
   Frequent memory allocation/deallocation introduces runtime overhead and fragmentation. Memory reuse is a critical engineering optimization for large-scale deep learning.

## Computational graph of forward and backward propagation
Example Code:
```python
import torch
x = torch.arange( 4.0, requires_grad = True )
y = x * x
u = y
z = u * x
z.backward()
x.grad
```

```mermaid
graph LR
    A["x"] -->|"u = y(x)"| B["u"]
    B -->|"z = f(x, u)"| C["z"]
    A -->|"z = f(x, u)"| C

    D["z"] -->|"∂f(x,u)/∂x"| E["x"]
    D -->|"∂f(x,u)/∂u"| F["u"]
    F -->|"dy(x)/dx"| G["x"]

    E --> H["∂z/∂x"]
    G --> H
```
## **In-depth Analysis of the Core Memory Management Mechanism**
Experimental Code:
```python
import torch

x = torch.arange( 4.0, requires_grad = True )
print( f"Before backward: x.grad = { x.grad }" )  # None

y = 2 * torch.dot( x, x )
y.backward()
print( f"After first backward: x.grad = { x.grad }" )
addr1 = id( x.grad )

y2 = x.sum()
y2.backward()
print( f"After second backward: x.grad = { x.grad }" )
addr2 = id( x.grad )
print( f"Memory reused? { addr1 == addr2 }" )

x.grad.zero_()
print( f"After zero_: addr = { id( x.grad ) }, same? { id(x.grad) == addr1 }" )

y3 = x.norm()
y3.backward()
print( f"After third backward: x.grad = { x.grad }" )
addr3 = id( x.grad )
print( f"Memory reused? { addr1 == addr3 }" )
```
> [!NOTE]
> **Running Output**
>
> Before backward: x.grad = None
>
> After first backward: x.grad = tensor([ 0.,  4.,  8., 12.])
>
> After second backward: x.grad = tensor([ 1.,  5.,  9., 13.])
>
> Memory reused? True
>
> After zero_: addr = 140370952333728, same? True
>
> After third backward: x.grad = tensor([0.0000, 0.2673, 0.5345, 0.8018])
>
> Memory reused? True

The results of the above code execution indicate:  
1. Before the first computation, `x.grad` points to `None`. `None` is a special null pointer / status flag, meaning that "`x.grad` has not yet been allocated memory, nor has it been computed."  
2. Due to the memory reuse mechanism for `x.grad`, the newly computed `x.grad` is only added to the data already stored at the memory address of the original `x.grad`.  
3. `zero_()` only resets the data stored at the memory address of `x.grad` to zero, without releasing the memory space.  

> [!IMPORTANT]
>
> The reason why `x.grad` has both memory reuse and data accumulation mechanisms is precisely because of the chain rule for partial derivatives: the gradient at the current node is the sum of the data transmitted along different paths reaching that node. This also reflects the conservation of memory resources – there is no need to create additional memory space to store the differentiation result from each chain; it is only necessary to directly accumulate the data onto `x.grad` at its fixed memory address.

## Functional Implementation
```cpp
using namespace std;
float *P_grad;
void new_apply()
{
	P_grad = NULL;
}
void update_grad( int Size, float input[], float ( *dif )( float x ) )
{
	if( P_grad == NULL )
		P_grad = new float [Size]();
	for( int i = 0; i < Size; i++ )
		P_grad[i] += dif( input[i] );
}
void clear_grad( int Size )
{
	if( P_grad == NULL )
		// Handle allocation failure
	fill( P_grad, P_grad + Size, 0.0f );
}
```