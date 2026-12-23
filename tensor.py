import numpy as np

class Tensor:
    def __init__(self, data, _children=(), _op=""):
        self.data = np.array(data, dtype=float)
        self._prev = set(_children)
        self._op = _op
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None

    def __repr__(self):
        return f"Tensor(data={self.data})"

    def __add__(self, other):
        out = Tensor(self.data + other.data, _children=(self, other), _op="+")

        def _backward():
            gs = out.grad
            if gs.shape != self.data.shape:
                gs = gs.sum(axis=0)
            go = out.grad
            if go.shape != other.data.shape:
                go = go.sum(axis=0)
            self.grad += gs
            other.grad += go
        out._backward = _backward
        return out

    def __mul__(self, other):
        out = Tensor(self.data * other.data, _children=(self, other), _op="*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __matmul__(self, other):
        out = Tensor(self.data @ other.data, _children=(self, other), _op="@")

        def _backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad
        out._backward = _backward
        return out

    def __neg__(self):
        out = Tensor(-self.data, _children=(self, ), _op="neg")

        def _backward():
            self.grad += -out.grad
        out._backward = _backward
        return out

    def __sub__(self, other):
        out = Tensor(self.data + (-other.data), _children=(self, other), _op="-")

        def _backward():
            self.grad += out.grad
            other.grad += -out.grad
        out._backward = _backward
        return out

    def __pow__(self, n):
        out = Tensor(self.data ** n, _children=(self, ), _op="**")

        def _backward():
            self.grad += n * self.data ** (n - 1) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        out = Tensor(np.tanh(self.data), _children=(self, ), _op="tanh")

        def _backward():
            self.grad += (1 - out.data**2) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Tensor(np.maximum(0, self.data), _children=(self, ), _op="relu")

        def _backward():
            self.grad += (self.data > 0) * out.grad
        out._backward = _backward
        return out

    def mean(self):
        out = Tensor(self.data.mean(), _children=(self, ), _op="mean")

        def _backward():
            self.grad += (out.grad / self.data.size)
        out._backward = _backward
        return out
        
    def sum(self):
        out = Tensor(self.data.sum(), _children=(self, ), _op="sum")

        def _backward():
            self.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def cross_entropy(self, labels):
        wm = self.data - self.data.max(axis=1, keepdims=True)
        e = np.exp(wm)
        s = e.sum(axis=1, keepdims=True)
        p = e / s
        l = p[np.arange(len(labels)), labels]
        L = -np.log(l).mean()
        out = Tensor(L, _children=(self, ), _op="ce")

        def _backward():
            g = p.copy()
            g[np.arange(len(labels)), labels] -= 1
            g = g / len(labels)
            self.grad += g * out.grad
        out._backward = _backward
        return out


    def backward(self):
        topo = []
        visited = set()
        def topo_search(n):
            if n not in visited:
                visited.add(n)
                children = n._prev
                for child in children:
                    topo_search(child)
                topo.append(n)
        topo_search(self)

        self.grad = np.ones_like(self.data)
        for node in reversed(topo):
            node._backward()
