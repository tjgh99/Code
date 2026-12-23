# one_neuron.py
# One-neuron network with hand-derived backprop. Plain Python, no NumPy.
#
#   z1 = w1*x + b1
#   a1 = ReLU(z1)
#   z2 = w2*a1 + b2
#   L  = 0.5*(z2 - y)^2


def relu(t):
    # ReLU(t) = max(0, t)
    return max(0, t)


def relu_derivative(t):
    # ReLU'(t) = 1 if t > 0, else 0
    if t > 0:
        return 1
    return 0


def forward(x, w1, b1, w2, b2, y):
    z1 = w1 * x + b1            # z1 = w1*x + b1
    a1 = relu(z1)               # a1 = ReLU(z1)
    z2 = w2 * a1 + b2           # z2 = w2*a1 + b2
    L = 0.5 * (z2 - y) ** 2     # L = 0.5*(z2 - y)^2
    return z1, a1, z2, L


def backward(x, w2, y, z1, a1, z2):
    delta2 = z2 - y                         # delta2 = z2 - y
    dw2 = delta2 * a1                       # dL/dw2 = delta2 * a1
    db2 = delta2                            # dL/db2 = delta2
    delta1 = delta2 * w2 * relu_derivative(z1)  # delta1 = delta2 * w2 * ReLU'(z1)
    dw1 = delta1 * x                        # dL/dw1 = delta1 * x
    db1 = delta1                            # dL/db1 = delta1
    return delta2, delta1, dw1, db1, dw2, db2


def update(w1, b1, w2, b2, dw1, db1, dw2, db2, eta):
    w1 = w1 - eta * dw1         # w1 <- w1 - eta * dL/dw1
    b1 = b1 - eta * db1         # b1 <- b1 - eta * dL/db1
    w2 = w2 - eta * dw2         # w2 <- w2 - eta * dL/dw2
    b2 = b2 - eta * db2         # b2 <- b2 - eta * dL/db2
    return w1, b1, w2, b2


def run_case(name, x, w1, b1, w2, b2, y, eta=None):
    print(f"=== {name} ===")
    print(f"inputs: x={x}, w1={w1}, b1={b1}, w2={w2}, b2={b2}, y={y}")

    # Forward pass
    z1, a1, z2, L = forward(x, w1, b1, w2, b2, y)
    print(f"z1 = {z1:.6f}")
    print(f"a1 = {a1:.6f}")
    print(f"z2 = {z2:.6f}")
    print(f"L  = {L:.6f}")

    # Backward pass
    delta2, delta1, dw1, db1_grad, dw2, db2_grad = backward(x, w2, y, z1, a1, z2)
    print(f"delta2 = {delta2:.6f}")
    print(f"delta1 = {delta1:.6f}")
    print(f"dL/dw1 = {dw1:.6f}")
    print(f"dL/db1 = {db1_grad:.6f}")
    print(f"dL/dw2 = {dw2:.6f}")
    print(f"dL/db2 = {db2_grad:.6f}")

    # One update step (only if a learning rate was given)
    if eta is not None:
        new_w1, new_b1, new_w2, new_b2 = update(
            w1, b1, w2, b2, dw1, db1_grad, dw2, db2_grad, eta
        )
        print(f"eta = {eta}")
        print(f"new w1 = {new_w1:.6f}")
        print(f"new b1 = {new_b1:.6f}")
        print(f"new w2 = {new_w2:.6f}")
        print(f"new b2 = {new_b2:.6f}")
        _, _, _, new_L = forward(x, new_w1, new_b1, new_w2, new_b2, y)
        print(f"new L after one step = {new_L:.6f}")
    print()


# Only runs when you execute `python3 one_neuron.py` directly
if __name__ == "__main__":
    run_case("TEST CASE 1", x=2, w1=0.5, b1=1, w2=3, b2=-1, y=4, eta=0.01)

x = 2
y = 4
w1 = 0.5
b1 = 1
w2 = 3
b2 = -1
eta = 0.01
for i in range(100):
    z1, a1, z2, L = forward(x, w1, b1, w2, b2, y)
    delta2, delta1, dw1, db1_grad, dw2, db2_grad = backward(x, w2, y, z1, a1, z2)
    w1, b1, w2, b2 = update(w1, b1, w2, b2, dw1, db1_grad, dw2, db2_grad, eta)
    print(i, f"{L:.6f}")