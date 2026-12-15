from engine import Value
from tensor import Tensor
import numpy as np

def gradcheck(f, xs, h=1e-6):
    vals = []
    for i in range(len(xs)):
        vals.append(Value(xs[i]))
    r = f(*vals)
    r.backward()

    grads = []
    for i in range(len(xs)):
        plus = xs.copy()
        plus[i] += h
        for t in range(len(plus)):
            plus[t] = Value(plus[t])
        minus = xs.copy()
        minus[i] -= h
        for t in range(len(minus)):
            minus[t] = Value(minus[t])
        rp = f(*plus)
        rm = f(*minus)
        grads.append((rp.data - rm.data) / (2*h))

    ok = True
    for i in range(len(xs)):
        if abs(vals[i].grad - grads[i]) > 1e-5:
            print(i, vals[i].grad, grads[i])
            ok = False

    return ok

def gradcheck_tensor(f, xs, h=1e-6):
    xs = [np.array(x, dtype=float) for x in xs]
    tens = []
    for i in range(len(xs)):
        tens.append(Tensor(xs[i]))
    r = f(*tens)
    r.backward()

    ok = True
    for i in range(len(xs)):
        for s in np.ndindex(xs[i].shape):
            plus = [x.copy() for x in xs]
            plus[i][s] += h
            for t in range(len(plus)):
                plus[t] = Tensor(plus[t])
            minus = [x.copy() for x in xs]
            minus[i][s] -= h
            for t in range(len(minus)):
                minus[t] = Tensor(minus[t])
            rp = f(*plus)
            rm = f(*minus)
            if abs((rp.data - rm.data) / (2*h) - tens[i].grad[s]) > 1e-5:
                print(i, s, (rp.data - rm.data) / (2*h), tens[i].grad[s])
                ok = False

    return ok



