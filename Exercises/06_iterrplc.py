import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize as optimization
import pycoda as coda
from pycoda import extra

plt.clf()
x = [0.18, 0.16, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05, 0.04, 0.02]


def clr(x):
    ''' CLR transform x '''
    gmean = np.exp(1./len(x)*sum([np.log(i) for i in x]))
    return [np.log(i/gmean) for i in x]


def func(params, xdata, ydata):
    ''' Dummy function for least squares fit '''
    return (ydata - np.dot(xdata, params))


clr_values = clr(x)
plt.plot(clr_values, 'o', color='maroon', markersize=12)

print('\nExercise 4.2')

data = pd.read_csv('04_exercise_data.csv', index_col=0)

# Iterative replacement


data_rplc = data.replace(0., 1.)

psi = [[1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
       [0,  1, -1, -1, -1, -1, -1, -1, -1, -1],
       [0,  0,  1, -1, -1, -1, -1, -1, -1, -1],
       [0,  0,  0,  1, -1, -1, -1, -1, -1, -1],
       [0,  0,  0,  0,  1, -1, -1, -1, -1, -1],
       [0,  0,  0,  0,  0,  1, -1, -1, -1, -1],
       [0,  0,  0,  0,  0,  0,  1, -1, -1, -1],
       [0,  0,  0,  0,  0,  0,  0,  1, -1, -1],
       [0,  0,  0,  0,  0,  0,  0,  0,  1, -1]]
normpsi = extra.norm(psi)

for _ in range(1000):
    for col in data.columns:
        rplc = [i for i in data[col].index if data[col].loc[i] == 0]

        ilr = data_rplc.coda.ilr(psi=normpsi)

        ilr_tmp = ilr.drop(rplc, axis=0)

        x0 = np.array([0., 0., 0., 0., 0., 0., 0., 0])
        ydata = np.array(ilr_tmp[0])
        xdata = np.transpose(np.array(ilr_tmp.drop(0, axis=1).T))
        par = optimization.leastsq(func, x0, args=(xdata, ydata))

        for i in rplc:
            ilr[0].iloc[i] = np.dot(par[0], ilr.drop(0, axis=1).iloc[i])

        tmpcol = data_rplc.columns
        data_rplc = ilr.coda.ilr_inv(psi=normpsi).coda.closure(1.)
        data_rplc.columns = tmpcol
        data_rplc = data_rplc[np.append(data_rplc.columns[-1], data_rplc.columns[0:-1])]


plt.scatter(np.linspace(0, 9, 10)+0.2, data_rplc.coda.clr().mean(axis=0), color='steelblue')
plt.errorbar(np.linspace(0, 9, 10)+0.2, data_rplc.coda.clr().mean(
    axis=0), yerr=data_rplc.coda.clr().std(axis=0), color='steelblue', ls='none', capsize=4)

plt.scatter(np.linspace(0, 9, 10)-0.2, data.coda.clr().mean(
    axis=0), color='seagreen')
plt.errorbar(np.linspace(0, 9, 10)-0.2, data.coda.clr().mean(
    axis=0), yerr=data.coda.clr().std(axis=0), color='seagreen', ls='none', capsize=4)
