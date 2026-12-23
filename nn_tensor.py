from tensor import Tensor
import numpy as np


class Linear:

    def __init__(self, nin, nout):
        self.w = Tensor(np.random.randn(nin, nout) * np.sqrt(1 / nin))
        self.b = Tensor(np.zeros(nout))

    def __call__(self, x):
        out = (x @ self.w + self.b)
        return out

    def parameters(self):
        return [self.w , self.b]


class MLP:

    def __init__(self, nin, nouts):
        tl = [nin] + nouts
        self.layers = [Linear(tl[i], tl[i+1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = layer(x).relu()
        return self.layers[-1](x)

    def parameters(self):
        params = []
        for l in self.layers:
            params.extend(l.parameters())
        return params

    def save(self, path):
        arrays = [p.data for p in self.parameters()]
        np.savez(path, *arrays)

    def load(self, path):
        d = np.load(path)
        for i, p in enumerate(self.parameters()):
            p.data = d[f"arr_{i}"]

def accuracy(n, x, y):
    r = n(Tensor(x))
    preds = r.data.argmax(axis=1)
    return (preds == y).mean()