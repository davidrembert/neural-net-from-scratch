import os
import urllib.request
import numpy as np
import matplotlib.pyplot as plt

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
PATH = "mnist.npz"

def load_mnist():
    if not os.path.exists(PATH):
        urllib.request.urlretrieve(URL, PATH) 
    d = np.load(PATH)
    return d["x_train"], d["y_train"], d["x_test"], d["y_test"]

def preprocess(x):
    return x.reshape(len(x), 784) / 255

def get_data():
    x_train, y_train, x_test, y_test = load_mnist()
    x_train = preprocess(x_train)
    x_test = preprocess(x_test)
    x_val = x_train[50000:]
    x_train = x_train[:50000]
    y_val = y_train[50000:]
    y_train = y_train[:50000]
    return x_train, y_train, x_val, y_val, x_test, y_test

if __name__ == "__main__":
    x_train, y_train, x_test, y_test = load_mnist()
    print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)

    i = 0         
    plt.imshow(x_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.show()