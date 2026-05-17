from reprlib import aRepr
import itertools
import math
import numpy as np
import pycodamath as coda
from pycodamath import pycoda
import pandas

# Exercise 3.2
# Aitchison inner product
print("Exercise 3.2")

x1 = [0.7, 0.4, 0.8]
y1 = [2.0, 8.0, 1.0]

# Close to 1
x = [1.0 / sum(x1) * i for i in x1]
y = [1.0 / sum(y1) * i for i in y1]
print(x, y)

logx = [np.log(i/j) for i, j in itertools.product(x, x)]
logy = [np.log(i/j) for i, j in itertools.product(y, y)]
# print(logx, logy)

inner_product = sum([i * j for i, j in zip(logx, logy)]) / (2.0 * len(x))
#print([i * j for i, j in zip(logx, logy)])
print(inner_product)

# Exercise 3.3
# Aitchinson norm, inner product and angle
print("Exercise 3.3")

x = [3.74, 9.35, 16.82, 18.69, 23.36, 28.04]
y = [9.35, 28.04, 16.82, 3.74, 18.69, 23.36]

# Inner product
logx = [np.log(i/j) for i, j in itertools.product(x, x)]
logy = [np.log(i/j) for i, j in itertools.product(y, y)]
inner_product = sum([i * j for i, j in zip(logx, logy)]) / (2.0 * len(x))
print(inner_product)

# Norms
norm_x = np.sqrt(sum([pow(np.log(i/j), 2) for i, j in itertools.product(x, x)]) / (2.0 * len(x)))
norm_y = np.sqrt(sum([pow(np.log(i/j), 2) for i, j in itertools.product(y, y)]) / (2.0 * len(y)))
print(norm_x, norm_y)

# Angle
angle = np.arccos(inner_product / (norm_x * norm_y))
print(math.degrees(angle))

# Exercises 3.4
# Atchison norm
print("Exercise 3.4")

x = [0.7, 0.4, 0.8]

a = np.sqrt(sum([pow(np.log(i/j), 2) for i, j in itertools.product(x, x)]) / (2.0 * len(x)))
b = sum([pow(np.log(i/j), 2) for i, j in itertools.product(x, x)]) / 4
print(a, b)

# Powering
alpha = 1/a
powered_x = [pow(i, alpha) for i in x]
print(powered_x)

norm_powered_x = np.sqrt(sum([pow(np.log(i/j), 2) for i, j in itertools.product(powered_x, powered_x)]) / (2.0 * len(powered_x)))
print(norm_powered_x)

# Exercise 3.5
# Rework exercise 2.6 with Aitchison distance
print("Exercise 3.5")

s1 = [79.07, 12.83, 8.10]
s2 = [31.74, 56.69, 11.57]

dist_1 = np.sqrt(sum([pow(np.log(i/j), 2) for i, j in itertools.product(s1, s2)]) / (2.0 * len(s1)))

# Close to 95%
s1_5 = [95.0 / sum(s1) * i for i in s1] + [5]
s2_5 = [95.0 / sum(s2) * i for i in s2] + [5]

dist_2 = np.sqrt(sum([pow(np.log(i/j), 2) for i, j in itertools.product(s1_5, s2_5)]) / (2.0 * len(s1_5)))

print("Dist1: ", dist_1, "Dist2: ", dist_2)
print(dist_1/dist_2)
