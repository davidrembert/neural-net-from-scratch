from nn import MLP

xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0]

n = MLP(3, [4, 4, 1])


##Gradient Descent Step
for i in range(500):
    rs = [n(s) for s in xs]
    loss = sum((r - y)**2 for r, y in zip(rs, ys))

    params = n.parameters()
    for p in params:
        p.grad = 0.0
    loss.backward()


    stepsize = 0.05
    for p in params:
        p.data += -stepsize * p.grad

    print(f"{i}. round Loss:{loss.data}")

rs = [n(s) for s in xs]
for i in range(len(rs)):
    print(f"Target: {ys[i]} Result: {rs[i].data}")