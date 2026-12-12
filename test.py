from nn import MLP
from viz import draw_dot

n = MLP(3, [4, 4, 1])
x = [2.0, 3.0, -1.0]
r = n(x)
print(r)

r.backward()
draw_dot(r).render('graph', view=True)