import numpy as np 
def forward(x, W1, b1, W2, b2, y):
    z1 = x @ W1 + b1            # z1 = W1*x + b1
    a1 = np.maximum(0, z1)      # a1 = ReLU(z1)
    z2 = a1 @ W2 + b2           # z2 = W2*a1 + b2
    L = 0.5 * (z2 - y) ** 2     # L = 0.5*(z2 - y)^2
    return z1, a1, z2, L

def backward(x, y, z1, a1, z2, W2):
    delta2 = z2 - y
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
x = np.array([[2.0]])
y = np.array([[4.0]])
W1 = np.array([[0.5]])
b1 = np.array([[1.0]])
W2 = np.array([[3.0]])
b2 = np.array([[-1.0]])
eta = 0.01

for i in range(100):
    z1, a1, z2, L = forward(x, W1, b1, W2, b2, y)
    dW1, db1, dW2, db2 = backward(x, y, z1, a1, z2, W2)
    W1, b1, W2, b2 = update(W1, b1, W2, b2, dW1, db1, dW2, db2, eta)
    print(i, f"{L.item():.6f}")
