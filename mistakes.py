import numpy as np
import matplotlib.pyplot as plt
from data import get_data
from nn_tensor import MLP
from tensor import Tensor

x_train, y_train, x_val, y_val, x_test, y_test = get_data()

n = MLP(784, [256, 128, 10])
n.load("params.npz")

preds = n(Tensor(x_test)).data.argmax(axis=1)
wrong = np.where(preds != y_test)[0]
print(f"{len(wrong)} of {len(x_test)} wrong")

unclear = [947, 1901, 740, 2070, 2654, 6783, 5600, 1393, 4823, 2462, 2597, 9839]
clear = [259, 8456, 495, 9280, 6045, 9500]

fig, axes = plt.subplots(3, 6, figsize=(10, 6))
for ax, i in zip(axes.flat, unclear + clear):
    ax.imshow(x_test[i].reshape(28, 28), cmap="gray")
    ax.set_title(f"label {y_test[i]}, net {preds[i]}")
    ax.axis("off")
plt.tight_layout()
plt.savefig("mistakes.png", dpi=150)
