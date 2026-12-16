from nn_tensor import MLP
import numpy as np
from tensor import Tensor

X = Tensor([
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
])

Y = Tensor([[1.0], [-1.0], [-1.0], [1.0]])


n = MLP(3, [4, 4, 1])


##Gradient Descent Step
for i in range(500):
    pred = n(X)
    loss = ((pred - Y) ** 2).mean()

    params = n.parameters()
    for p in params:
        p.grad = np.zeros_like(p.data)
    loss.backward()


    stepsize = 0.1
    for p in params:
        p.data += -stepsize * p.grad

    print(f"{i}. round Loss:{loss.data}")

for p, y in zip(pred.data, Y.data):
    print(f"Target: {y[0]} Result: {p[0]:.3f}")