import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", message=".*encountered in matmul")
rng = np.random.default_rng(0)


def softmax(z):
    exps = np.exp(z)                                  # e^z for every entry
    total = np.sum(exps, axis=1, keepdims=True)       # one total per row
    return exps / total                               # each row divided by its own total


def init_params(n_in, n_hidden, n_out):
    W1 = 0.1 * rng.standard_normal((n_in, n_hidden))    # 50 x 16
    b1 = np.zeros((1, n_hidden))                        # 1 x 16
    W2 = 0.1 * rng.standard_normal((n_hidden, n_out))   # 16 x 5
    b2 = np.zeros((1, n_out))                           # 1 x 5
    return W1, b1, W2, b2


def forward(x, W1, b1, W2, b2, y):
    z1 = x @ W1 + b1
    a1 = np.maximum(0, z1)                    # ReLU
    z2 = a1 @ W2 + b2
    y_hat = softmax(z2)
    N = x.shape[0]                            # number of windows
    L = -np.sum(y * np.log(y_hat)) / N        # average loss
    return z1, a1, z2, y_hat, L


def backward(x, y, z1, a1, y_hat, W2):
    N = x.shape[0]
    delta2 = (y_hat - y) / N                         # averaged over the windows
    dW2 = a1.T @ delta2
    db2 = np.sum(delta2, axis=0, keepdims=True)      # add up the rows
    delta1 = (delta2 @ W2.T) * (z1 > 0)
    dW1 = x.T @ delta1
    db1 = np.sum(delta1, axis=0, keepdims=True)      # add up the rows
    return dW1, db1, dW2, db2


def update(W1, b1, W2, b2, dW1, db1, dW2, db2, eta):
    W1 = W1 - eta * dW1
    b1 = b1 - eta * db1
    W2 = W2 - eta * dW2
    b2 = b2 - eta * db2
    return W1, b1, W2, b2


def numerical_gradient(P):
    h = 1e-5
    grad = np.zeros(P.shape)
    for i in range(P.shape[0]):          # each row
        for j in range(P.shape[1]):      # each column
            old = P[i, j]
            P[i, j] = old + h
            L_plus = forward(x, W1, b1, W2, b2, y)[4]     # [4] is L
            P[i, j] = old - h
            L_minus = forward(x, W1, b1, W2, b2, y)[4]
            P[i, j] = old
            grad[i, j] = (L_plus - L_minus) / (2 * h)
    return grad


# ---------- setup ----------
W1, b1, W2, b2 = init_params(50, 16, 5)
x = rng.standard_normal((32, 50))         # 32 fake windows
labels = rng.integers(0, 5, size=32)      # a random phase, 0-4, for each
y = np.eye(5)[labels]                     # turns each label into a one-hot row
eta = 0.1

# ---------- gradient check ----------
z1, a1, z2, y_hat, L = forward(x, W1, b1, W2, b2, y)
dW1, db1, dW2, db2 = backward(x, y, z1, a1, y_hat, W2)
print("GRADIENT CHECK")
for name, P, dP in [("W1", W1, dW1), ("b1", b1, db1), ("W2", W2, dW2), ("b2", b2, db2)]:
    error = np.max(np.abs(numerical_gradient(P) - dP))
    result = "PASS" if error < 1e-6 else "FAIL"
    print(f"  {name}   {error:.1e}   {result}")

# ---------- training ----------
losses = []
print("\nTRAINING")
print("  step     loss   correct")
for i in range(100):
    z1, a1, z2, y_hat, L = forward(x, W1, b1, W2, b2, y)
    dW1, db1, dW2, db2 = backward(x, y, z1, a1, y_hat, W2)
    W1, b1, W2, b2 = update(W1, b1, W2, b2, dW1, db1, dW2, db2, eta)
    losses.append(L)
    if i % 10 == 0 or i == 99:                 # print every 10th step
        correct = np.sum(np.argmax(y_hat, axis=1) == labels)
        print(f"  {i:4d}   {L:.4f}   {correct:2d}/{len(labels)}")

# ---------- loss graph ----------
plt.plot(losses)
plt.xlabel("Training step")
plt.ylabel("Loss")
plt.title(f"Training loss (learning rate {eta})")
plt.ylim(bottom=0)
plt.savefig("loss.png", dpi=200)
plt.show()