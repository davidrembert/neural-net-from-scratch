from data import get_data
from nn_tensor import MLP, accuracy


n = MLP(784, [256, 128, 10])
x_train, y_train, x_val, y_val, x_test, y_test = get_data()


n.load("params.npz")
acc = accuracy(n, x_test, y_test)
print(f"Test accuracy: {acc:.2%}")