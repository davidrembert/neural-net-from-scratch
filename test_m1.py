from engine import Value

x1 = Value(2.0, label="x1")
x2 = Value(0.0, label="x2")
w1 = Value(-3.0, label="w1")
w2 = Value(1.0, label="w2")
b = Value(6.8813735870195432, label="b")

n = x1*w1 + x2*w2 + b
o = n.tanh()
o.backward()


from viz import draw_dot
draw_dot(o).render('graph', view=True)