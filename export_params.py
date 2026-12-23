import numpy as np
from nn_tensor import MLP

n = MLP(784, [256, 128, 10])
n.load("params.npz")

flat = np.concatenate([p.data.flatten() for p in n.parameters()])
flat.astype("<f4").tofile("docs/params.bin")
print(f"{len(flat)} parameters exported")
