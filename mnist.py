import numpy as np
from data import get_data
from nn_tensor import MLP
from tensor import Tensor

def accuracy(n, x, y):
    r = n(Tensor(x))
    preds = r.data.argmax(axis=1)
    return (preds == y).mean()

n = MLP(784, [256, 128, 10])
x_train, y_train, x_val, y_val, x_test, y_test = get_data()

step = 0.1
for e in range(15):
    if e >= 10:
        step = 0.025
    perm = np.random.permutation(len(x_train))
    x_train = x_train[perm]
    y_train = y_train[perm]
    losses = []
    for i in range(0, len(x_train), 64):
        o = n(Tensor(x_train[i:i+64]))
        L = o.cross_entropy(y_train[i:i+64])
        params = n.parameters()
        for p in params:
            p.grad = np.zeros_like(p.data)
        L.backward()
        for p in params:
            p.data += -step * p.grad
        losses.append(L.data)
    print(f"Epoch {e}: loss {np.mean(losses):.3f}, validation accuracy {accuracy(n, x_val, y_val):.1%}")