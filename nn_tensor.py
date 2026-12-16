from tensor import Tensor
import numpy as np


class Linear:

    def __init__(self, nin, nout):
        self.w = Tensor(np.random.uniform(-1, 1, (nin, nout)))
        self.b = Tensor(np.random.uniform(-1, 1, (nout,)))

    def __call__(self, x):
        out = (x @ self.w + self.b).tanh()
        return out

    def parameters(self):
        return [self.w , self.b]


class MLP:

    def __init__(self, nin, nouts):
        tl = [nin] + nouts
        self.layers = [Linear(tl[i], tl[i+1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        params = []
        for l in self.layers:
            params.extend(l.parameters())
        return params