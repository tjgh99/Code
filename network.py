import numpy as np
def softmax(z):
    exps =  np.exp(z)        # e^z for every entry
    total = np.sum(exps)         # add up all the entries of exps
    return exps/total          # exps divided by total

rng = np.random.default_rng(0)

def init_params(n_in, n_hidden, n_out):
    W1 = 0.1 * rng.standard_normal((n_in, n_hidden))    # 50 x 16
    b1 = np.zeros((1, n_hidden))                        # 1 x 16
    W2 = 0.1 * rng.standard_normal((n_hidden, n_out))   # 16 x 5
    b2 = np.zeros((1, n_out))                           # 1 x 5
    return W1, b1, W2, b2

def forward(x, W1, b1, W2, b2, y):
    z1 = x @ W1 + b1           # same as one_neuron_numpy.py
    a1 =  np.maximum(0, z1)          # same
    z2 = a1 @ W2 + b2    # same
    y_hat = softmax(z2)   # your softmax function, applied to z2
    L = -np.sum(y * np.log(y_hat))
    return z1, a1, z2, y_hat, L

def backward(x, y, z1, a1, y_hat, W2):
    delta2 = y_hat - y
    dW2 =   a1.T @ delta2         # a1 transpose times delta2
    db2 =    delta2        # just delta2
    delta1 = (delta2 @ W2.T) * (z1 > 0)        # (delta2 times W2 transpose) * (z1 > 0)
    dW1 = x.T @ delta1           # x transpose times delta1
    db1 = delta1           # just delta1
    return dW1, db1, dW2, db2
def update(W1, b1, W2, b2, dW1, db1, dW2, db2, eta):
    W1 = W1 - eta * dW1         # W1 <- W1 - eta * dL/dW1
    b1 = b1 - eta * db1         # b1 <- b1 - eta * dL/db1
    W2 = W2 - eta * dW2         # W2 <- W2 - eta * dL/dW2
    b2 = b2 - eta * db2         # b2 <- b2 - eta * dL/db2
    return W1, b1, W2, b2

def numerical_gradient(P):
    h = 1e-5
    grad = np.zeros(P.shape)
    for i in range(P.shape[0]):          # each row
        for j in range(P.shape[1]):      # each column
            old = P[i, j]
            P[i, j] = old + h
            L_plus = forward(x, W1, b1, W2, b2, y)[4]    # [4] is L
            P[i, j] = old - h
            L_minus = forward(x, W1, b1, W2, b2, y)[4]
            P[i, j] = old
            grad[i, j] = (L_plus - L_minus) / (2*h)
    return grad
W1, b1, W2, b2 = init_params(50, 16, 5)
x = rng.standard_normal((1, 50))              # one fake window of 50 readings
y = np.array([[0.0, 0.0, 1.0, 0.0, 0.0]])     # labeled "coast"
eta = 0.01
z1, a1, z2, y_hat, L = forward(x, W1, b1, W2, b2, y)
dW1, db1, dW2, db2 = backward(x, y, z1, a1, y_hat, W2)
print("W1", np.max(np.abs(numerical_gradient(W1) - dW1)))
print("b1", np.max(np.abs(numerical_gradient(b1) - db1)))
print("W2", np.max(np.abs(numerical_gradient(W2) - dW2)))
print("b2", np.max(np.abs(numerical_gradient(b2) - db2)))
for i in range(100):
    z1, a1, z2, y_hat, L = forward(x, W1, b1, W2, b2, y)
    dW1, db1, dW2, db2 = backward(x, y, z1, a1, y_hat, W2)
    W1, b1, W2, b2 = update(W1, b1, W2, b2, dW1, db1, dW2, db2, eta)
    print(i, f"{L:.6f}")

print(y_hat)