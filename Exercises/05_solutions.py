import matplotlib.pyplot as plt
import numpy as np
from numpy.linalg import inv, det
import pandas as pd
import pycodamath as coda


print('\nExercise 5.1')

data = np.array([[0.03, 0.94, 0.03], [0.04, 0.85, 0.11], [0.12, 0.86, 0.02]])

# ALR transform using last part
alr = np.array([[np.log(i[0]/i[2]), np.log(i[1]/i[2])] for i in data])

# Mean of ALR
mu = np.mean(alr, axis=0)
print("mu: ", mu)

# Covariamce of ALR
sigma = np.cov(alr.T)
print("sigma: ", sigma)

# The invariant pivot
pivot = (alr-mu) @ inv(sigma) @ (alr-mu).T
print(pivot[0][0])
# 1.33

# Now do the same, but with a different denominator in the ALR transform
# ALR transform using first part
alr = np.array([[np.log(i[1]/i[0]), np.log(i[2]/i[0])] for i in data])

# Mean of ALR
mu = np.mean(alr, axis=0)
print("mu: ", mu)

# Covariamce of ALR
sigma = np.cov(alr.T)
print("sigma: ", sigma)

# The invariant pivot
pivot = (alr-mu) @ inv(sigma) @ (alr-mu).T
print(pivot[0][0])
# 1.33, the same

print('\nExercise 5.2')

# SNR(x)
x = np.array([1,2])
x0 = sum(x)
varx = x*(x0-x)/(x*x*(x+1))
snr = x/np.sqrt(varx)
print(snr)

# SNR(y)
y = np.array([1,99])
y0 = sum(y)
vary = y*(y0-y)/(y*y*(y+1))
snr = y/np.sqrt(vary)
print(snr)

# As the total count goes higher (3 vs 100), the total variance goes up. The relative variance goes down for the
# large count, but it goes up for the small count.

print('\nExercise 5.3')

# We are looking for the player with least variance across their four series.

# First load the data
data = pd.read_csv('05_pogodata.csv', sep=';', index_col=0, skiprows=1)

players = {'Ko', 'Jao', 'Ip', 'Mak', 'Ng', 'Ho', 'Lam'}
# Calculate the determinant of the covariance matrix for each player
# Using the pycodamath package for ALR transformation
result = {}
for player in players:
    result[player]=det(data.loc[player].coda.alr(part='First').cov().values)

# Sort the result
sorted_result = dict(sorted(result.items(), key=lambda item: item[1]))
for key in sorted_result:
    print(key, sorted_result[key])

# Player Lam is most consisten across his four jumps


# Question 2
# CLR transform each players 4 jumps. Positive CLR values means longer than average jumps and vice versa
# for negative CLR values. Calculate the (arithmetic) average of each players CLR values. The player
# with the highest average CLR[0] did best on his first jump and the player with the highest average CLR[2] did
# best on his last jump.
#

# First CLR transform the data
clr = data.coda.clr()

# for each player, calculate the mean CLR value
result={}
for player in players:
    result[player] = clr.loc[player].mean()

for key in result:
    print(key)
    print(result[key])

# Player Jao did best of all on his first jump (average clr=0.35) and player
# Ng did best on his last jump (average clr=0.23)



