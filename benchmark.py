import sys
import time
import numpy as np
import nn
import nn_tensor
from tensor import Tensor

sys.setrecursionlimit(10000)

x = np.random.rand(32, 784)
y = np.random.rand(32, 10)
step = 0.0001

def value_step(n):
    xs = x.tolist()
    ys = y.tolist()
    rs = [n(s) for s in xs]
    loss = 0
    for r, t in zip(rs, ys):
        for r1, t1 in zip(r, t):
            loss = loss + (r1 - t1)**2

    params = n.parameters()
    for p in params:
        p.grad = 0.0
    loss.backward()
    for p in params:
        p.data += -step * p.grad

def tensor_step(n):
    o = n(Tensor(x))
    loss = ((o - Tensor(y))**2).sum()

    params = n.parameters()
    for p in params:
        p.grad = np.zeros_like(p.data)
    loss.backward()
    for p in params:
        p.data += -step * p.grad


n1 = nn.MLP(784, [32, 10])
n2 = nn_tensor.MLP(784, [32, 10])

start = time.perf_counter()
value_step(n1)
value_time = time.perf_counter() - start

start = time.perf_counter()
for i in range(1000):
    tensor_step(n2)
tensor_time = (time.perf_counter() - start) / 1000

print(f"Value engine: {value_time:.2f} s per step")
print(f"Tensor engine: {tensor_time * 1000:.3f} ms per step")
print(f"Speedup: {value_time / tensor_time:,.0f}x")