import numpy as np
from data import get_data
from nn_tensor import MLP
from tensor import Tensor
import matplotlib.pyplot as plt

def accuracy(n, x, y):
    r = n(Tensor(x))
    preds = r.data.argmax(axis=1)
    return (preds == y).mean()

n = MLP(784, [256, 128, 10])
x_train, y_train, x_val, y_val, x_test, y_test = get_data()

step = 0.1
loss_history = []
acc_history = []
for e in range(15):
    if e >= 10:
        step = 0.025
    perm = np.random.permutation(len(x_train))
    x_train = x_train[perm]
    y_train = y_train[perm]
    losses = []
    for i in range(0, len(x_train) - 63, 64):
        o = n(Tensor(x_train[i:i+64]))
        L = o.cross_entropy(y_train[i:i+64])
        params = n.parameters()
        for p in params:
            p.grad = np.zeros_like(p.data)
        L.backward()
        for p in params:
            p.data += -step * p.grad
        losses.append(L.data)
    loss = np.mean(losses)
    acc = accuracy(n, x_val, y_val)
    loss_history.append(loss)
    acc_history.append(acc)
    print(f"Epoch {e}: loss {loss:.3f}, validation accuracy {acc:.1%}")


n.save("params.npz")


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(loss_history)
ax1.set(title="Training loss", xlabel="Epoch")
ax2.plot(acc_history)
ax2.set(title="Validation accuracy", xlabel="Epoch")
plt.tight_layout()
plt.savefig("learning_curve.png", dpi=150)