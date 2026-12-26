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


# ---------- data ----------
def make_spirals(n_per_arm):
    points = []
    labels = []
    for arm in range(3):
        r = np.linspace(0.05, 1, n_per_arm)          # distance from the center
        theta = 4 * r + arm * 2 * np.pi / 3          # angle grows with r, so it spirals
        theta = theta + 0.15 * rng.standard_normal(n_per_arm)   # noise
        px = r * np.cos(theta)       # x-coordinate from r and theta
        py = r * np.sin(theta)        # y-coordinate from r and theta
        points.append(np.column_stack([px, py]))
        labels.append(np.full(n_per_arm, arm))
    return np.vstack(points), np.concatenate(labels)

x_all, labels_all = make_spirals(200)

# shuffle, so the arms are mixed together
order = rng.permutation(len(x_all))
x_all = x_all[order]
labels_all = labels_all[order]

# split: first 80% to train, the rest to test
n_train = int(0.8 * len(x_all))
x_train, labels_train = x_all[:n_train], labels_all[:n_train]
x_test, labels_test = x_all[n_train:], labels_all[n_train:]

print("train:", x_train.shape, "  test:", x_test.shape)

plt.figure(figsize=(6, 6))
plt.scatter(x_all[:, 0], x_all[:, 1], c=labels_all, s=15)
plt.gca().set_aspect("equal")
plt.title("Three spiral arms")
plt.savefig("spirals_data.png", dpi=200)
plt.show()
# ---------- training ----------
y_train = np.eye(3)[labels_train]          # one-hot rows
y_test = np.eye(3)[labels_test]

W1, b1, W2, b2 = init_params(2, 16, 3)     # inputs, hidden, outputs
eta = 1.0
batch_size = 32

def accuracy(x, y, labels):
    y_hat = forward(x, W1, b1, W2, b2, y)[3]
    return np.mean(np.argmax(y_hat, axis=1) == labels)

print("\n epoch    loss   train    test")
for epoch in range(501):
    order = rng.permutation(n_train)             # new shuffle each epoch
    for start in range(0, n_train, batch_size):  # 0, 32, 64, ...
        batch = order[start : start + batch_size]
        x = x_train[batch]
        y = y_train[batch]
        z1, a1, z2, y_hat, L = forward(x, W1, b1, W2, b2, y)
        dW1, db1, dW2, db2 = backward(x, y, z1, a1, y_hat, W2)
        W1, b1, W2, b2 = update(W1, b1, W2, b2, dW1, db1, dW2, db2, eta)
    if epoch % 50 == 0:
        L_train = forward(x_train, W1, b1, W2, b2, y_train)[4]
        train_acc = accuracy(x_train, y_train, labels_train)
        test_acc = accuracy(x_test, y_test, labels_test)
        print(f"  {epoch:4d}  {L_train:.4f}   {train_acc:.1%}   {test_acc:.1%}")
# ---------- map of what it learned ----------
side = np.linspace(-1.2, 1.2, 300)
gx, gy = np.meshgrid(side, side)                     # 300 x 300 grid of spots
grid = np.column_stack([gx.ravel(), gy.ravel()])     # 90,000 rows of (x, y)

y_fake = np.zeros((len(grid), 3))                    # forward needs a y, but we ignore the loss
y_hat = forward(grid, W1, b1, W2, b2, y_fake)[3]        # run forward on the grid, and keep only y_hat
picks = np.argmax(y_hat, axis=1)        # the most likely arm for each row

plt.figure(figsize=(6, 6))
plt.contourf(gx, gy, picks.reshape(gx.shape), levels=[-0.5, 0.5, 1.5, 2.5], alpha=0.35)
plt.scatter(x_test[:, 0], x_test[:, 1], c=labels_test, s=20, edgecolors="black", linewidths=0.5)
plt.gca().set_aspect("equal")
plt.title(f"What the network learned (learning rate {eta})")
plt.savefig("spirals_map.png", dpi=200)
plt.show()