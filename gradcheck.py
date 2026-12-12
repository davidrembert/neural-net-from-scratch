from engine import Value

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


print(gradcheck(lambda a, b: (a * b + a).tanh(), [0.5, -0.3]))
print(gradcheck(lambda a: 1 - a, [3]))