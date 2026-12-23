import numpy as np
import torch
from data import get_data
from nn_tensor import MLP
from tensor import Tensor

x_train, y_train, x_val, y_val, x_test, y_test = get_data()
x = x_train[:64]
y = y_train[:64]

n = MLP(784, [256, 128, 10])
L = n(Tensor(x)).cross_entropy(y)
L.backward()

params = n.parameters()
tp = [torch.tensor(p.data, requires_grad=True) for p in params]
w1, b1, w2, b2, w3, b3 = tp

o = torch.relu(torch.tensor(x) @ w1 + b1)
o = torch.relu(o @ w2 + b2)
o = o @ w3 + b3
tL = torch.nn.functional.cross_entropy(o, torch.tensor(y, dtype=torch.long))
tL.backward()

diff = max(np.abs(p.grad - t.grad.numpy()).max() for p, t in zip(params, tp))
print(f"Loss: mine {L.data:.6f}, PyTorch {tL.item():.6f}")
print(f"Biggest gradient difference: {diff:.1e}")
