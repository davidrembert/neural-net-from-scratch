from engine import Value

a = Value(2.0, label="a")
b = Value(-3.0, label="b")
c = Value(10.0, label="c")
f = Value(-2.0, label="f")

e = a * b
e.label = "e"
d = e + c
d.label = "d"
L = d * f
L.label = "L"

print(L)
print(L._op)
print(L._prev)

from viz import draw_dot
draw_dot(L).render('graph', view=True)