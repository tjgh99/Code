import numpy as np

a = np.array([[1, 2, 3]])
W = np.array([[1, 0],
              [0, 1],
              [2, 2]])
b = np.array([-10, 1])
z = a @ W + b
a1 = np.maximum(0, z)

print(a.shape)
print(W.shape)
print(a @ W)
print(W.T)
print(z) 
print(a1)