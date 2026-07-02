## I. The Essence of Backpropagation – Computational Graphs and the Chain Rule
As a freshman, when I saw the example code below for "applying the PyTorch model framework for automatic differentiation (AD)", I was initially confused by its AD method:  
① `y` is a concrete value 28. If we only know a specific function value, differentiation is impossible. So how does PyTorch obtain the gradient of `y` with respect to `x`?  
② What operations does `y.backward()` actually involve?  
This confusion drove me to dig into the underlying mechanics.