import numpy as np 
import os, gzip, urllib.request, struct
import pandas as pd
import matplotlib.pyplot as plt


BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "x_train" : "train-images-idx3-ubyte.gz",
    "y_train" : "train-labels-idx1-ubyte.gz",
    "x_test" : "t10k-images-idx3-ubyte.gz",
    "y_test" : "t10k-labels-idx1-ubyte.gz"
}

def download(NAME, Folder="mnist"):
    """ This frunction will download the dataset from the internet into folder Called mnist """
    os.makedirs(Folder, exist_ok=True)
    path = os.path.join(Folder, NAME)
    if not os.path.exists(path):
        urllib.request.urlretrieve(BASE + NAME, path)
    return path

def load_idx(path):
    """ This function to load the idx files, and read the header for every file to know the info for it """
    with gzip.open(path, "rb") as f: # Open the files and unzip the gz file
        magic, = struct.unpack(">I", f.read(4)) # big-endian 4-byte int 
        ndim = magic & 0xFF                      # last byte = number of dimensions
        shape = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(shape)


x_train = load_idx(download(FILES["x_train"]))
x_test = load_idx(download(FILES["x_test"]))
y_train = load_idx(download(FILES["y_train"]))
y_test = load_idx(download(FILES["y_test"]))


# Now we are going to flatten and scale the Dataset
# Before that the data where as this shape (60000, 28, 28) now with the reshape it like (6000, 784)
# And for the .astype() the data is uint8 which mean the color from 0 - 255 and this will distroy the data we need to make the data between 0 - 1 
# So we turn it into float32. why not float64 because the 32 is less memory taker and more prestion 
X_train = x_train.reshape(60000, 784).astype(np.float32) / 255.0
X_test = x_test.reshape(10000, 784).astype(np.float32) / 255.0 



def one_hot(y, num_clases=10):
    """ This function we take the dataset that we want to predict and return matrix with 10 zeros and 1 one to tell the neurons this right or wrong """
    out = np.zeros((len(y), num_clases), dtype=np.float32)
    for i in range(len(y)):
        label = y[i]
        out[i, label] = 1.0
    return out


Y_one_hot_train = one_hot(y_train)
Y_one_hot_test = one_hot(y_test)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
    return z * (1 - z)

def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def cross_entropy_loss(y_true, y_pred):
    return -np.mean(np.sum(y_true * np.log(y_pred + 1e-9), axis=1))

def accuracy(y_true, y_pred):
    return np.mean(np.argmax(y_true, axis=1) == np.argmax(y_pred, axis=1))


class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.1):
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size)) 
        self.learning_rate = learning_rate

    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = softmax(self.z2)
        return self.a2

    def backward(self, X, y_true, y_pred):
        m = X.shape[0]

        dz2 = y_pred - y_true
        dw2 = np.dot(self.a1.T , dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m

        dz1 = np.dot(dz2, self.W2.T) * sigmoid_derivative(self.a1)
        dw1 = np.dot(X.T, dz1) / m 
        db1 = np.sum(dz1, axis=0, keepdims=True) / m

        self.W1 -= self.learning_rate * dw1
        self.b1 -= self.learning_rate * db1
        self.W2 -= self.learning_rate * dw2
        self.b2 -= self.learning_rate * db2

    def train(self, X, y, epochs=10, batch_size=64):
        m = X.shape[0]
        for epoch in range(epochs):
            idx = np.random.permutation(m)
            for i in range(0, m, batch_size):
                batch = idx[i:i + batch_size]
                xb, yb = X[batch], y[batch]

                y_pred = self.forward(xb)
                self.backward(xb, yb, y_pred=y_pred)

            loss = cross_entropy_loss(y, self.forward(X))
            print(f"Epoch {epoch}, Loss: {loss:.2f}")

    def predict(self, X):
        y_pred = self.forward(X)
        return np.argmax(y_pred, axis=1)


input_size = 784
hidden_size = 64
output_size = 10
learning_rate = 0.1


nn = NeuralNetwork(input_size, hidden_size, output_size, learning_rate)
nn.train(X_train, Y_one_hot_train, epochs=1000)

y_test_pred = nn.predict(X_test)
test_accuracy = accuracy(Y_one_hot_test, one_hot(y_test_pred))
print(f"Test Accuracy: {test_accuracy * 1:.2f}%")

np.savez("mnist_weights.npz", W1=nn.W1, b1=nn.b1, W2=nn.W2, b2=nn.b2)