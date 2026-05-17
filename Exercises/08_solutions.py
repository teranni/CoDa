import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as ss
from scipy.cluster.vq import kmeans
from Exercises.som import MiniSOM, plot_umatrix_with_labels

print('\nExercise 8.1')

def norm(balances):
    ''' Normalize a matrix of balances '''
    psi = []
    for row in balances:
        minus = sum(1 for i in row if i < 0)
        plus = sum(1 for i in row if i > 0)
        psi.append([1/plus*np.sqrt(plus*minus/(plus+minus)) if i > 0 else -1/minus *
                    np.sqrt(plus*minus/(plus+minus)) if i < 0 else 0 for i in row])

    psi = np.array(psi)
    return psi


balances = np.array([[ 1, 1, 1, 1, 1,-1,-1,-1,-1],
                     [ 1, 1,-1,-1, 1, 0, 0, 0, 0],
                     [ 1, 1, 0, 0,-1, 0, 0, 0, 0],
                     [ 1,-1, 0, 0, 0, 0, 0, 0, 0],
                     [ 0, 0, 1,-1, 0, 0, 0, 0, 0],
                     [ 0, 0, 0, 0, 0, 1,-1, 1,-1],
                     [ 0, 0, 0, 0, 0, 1, 0,-1, 0],
                     [ 0, 0, 0, 0, 0, 0, 1, 0,-1]])

# normalization using function above
psi = norm(balances)

data = pd.read_csv('../Data/protein.csv', sep=';', index_col=0)
data = data[data.columns[:-2]]

vrmtrx = np.var(np.log(data.values[:, :, None]*1./data.values[:, None]), axis=0)
T = pd.DataFrame(vrmtrx, columns=data.columns, index=data.columns)

S = -0.5 * psi @ T @ psi.T
R = pd.DataFrame([[S.values[j,i]/np.sqrt(S.values[i,i]*S.values[j,j]) for i in range(8)] for j in range(8)])

# Max correlation is between balance 0 and 6: 0.64
print(sorted([R[i].nlargest(2).iloc[-1] for i in R.columns])[-1])

# A slight change to the last three balances by flipping starch and nuts in balance 5:
balances = np.array([[ 1, 1, 1, 1, 1,-1,-1,-1,-1],
                     [ 1, 1,-1,-1,-1, 0, 0, 0, 0],
                     [ 0, 0, 1, 1,-1, 0, 0, 0, 0],
                     [ 1,-1, 0, 0, 0, 0, 0, 0, 0],
                     [ 0, 0, 1,-1, 0, 0, 0, 0, 0],
                     [ 0, 0, 0, 0, 0, 1, 1,-1,-1],
                     [ 0, 0, 0, 0, 0, 1,-1, 0, 0],
                     [ 0, 0, 0, 0, 0, 0, 0, 1,-1]])


psi = norm(balances)
S = -0.5 * psi @ T @ psi.T
R = pd.DataFrame([[S.values[j,i]/np.sqrt(S.values[i,i]*S.values[j,j]) for i in range(8)] for j in range(8)])

# Max correlation is between balance 1 and 2: 0.80
print(sorted([R[i].nlargest(2).iloc[-1] for i in R.columns])[-1])


print('\nExercise 8.2')
clr = np.log(data.T/ss.gmean(data.T)).T
som = MiniSOM(grid=(32,32), learning_rate=0.5, n_iter=2000, random_seed=42)
som.fit(clr)
x=np.array([10.7, 6.5, 4.0, 13.2, 7.8, 40.4, 2.6, 5.7, 9.1])
clr.loc['x'] = np.log(x/ss.gmean(x))
plot_umatrix_with_labels(som, clr, clr.index)
plt.show()

print("Person x most likely lives somewhere in or around the Mediterranean Sea.")

input('Press a key to continue')
plt.clf()


print('\nExercise 8.3')
# Extract sub-composition (and center. Not necessary, but gives a better visualization in a ternary plot)
sub = data[['Cereals','Nuts','White meat']]
sub=sub/ss.gmean(sub)

# Define a basis and normalize
balances = np.array([[1,1,-1],[1,-1,0]])
psi = norm(balances)

# ILR transform
clr = np.log(sub.T/ss.gmean(sub.T)).T
ilr = np.dot(clr, psi.T)

# Do k-mean with 2 cluster. [0] -> the cluster coordinates
clusters = kmeans(ilr, 2)[0]

# pc1 from table 7.2.3 in notes
pc1 = np.array([-0.554, -3.076, 3.630])

# Get a compositional line (using formula y=alpha odot exp(pc1) from 7.2.3. Do not perturb 
# with the geometric mean, because the sub-composition has already been centered above
x=np.array([pow(np.exp(pc1),i) for i in [-.2, .2]])

# ILR transform the PC1 line for comparison in ILR space
clrx = np.log([x[i]/ss.gmean(x, axis=1)[i] for i in [0,1]])
ilrx = np.dot(clrx, psi.T)

# Plot everything
print("Plot ILR coordinates, k-means, clusters, and First principal component") 
plt.plot(*zip(*ilr), 'o', color='black')
plt.plot(*zip(*clusters), 'x', markersize=15, color='steelblue')
plt.plot(*zip(*clusters), '-', color='steelblue')
plt.plot(*zip(*ilrx), '-', color='maroon')






