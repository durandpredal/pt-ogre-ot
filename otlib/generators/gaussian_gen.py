import numpy as np
from math import dist

np.random.seed(0)

def hist_gaussian(m, sigma, N=1000, b=100):
    """
    Generate histogram (hist_p) of a gaussian of mean m and standart deviation sigma.
    Input: m: mean, sigma: standard deviation, N: number of sample, b: size of the histogram and x
    Output: hist_p, vals: hist_p[i] is the probability of the bin which as for mean vals[i]
    """
    s = np.random.normal(m, sigma, N)
    hist, edge_bin = np.histogram(s, bins=b)
    hist_p = hist / N

    hist_f = []
    vals = []
    for idx, prob in enumerate(hist_p):
        if prob > 1e-12:
            hist_f.append(hist_p[idx])
            vals.append((edge_bin[idx]+edge_bin[idx+1])/2) 
    return hist_f, vals


def gaussian_gen(m_a,sigma_a,m_b,sigma_b, N=1000, n=100):
    # Generation of histogram
    a,x = hist_gaussian(m_a,sigma_a,N,n)
    b,y = hist_gaussian(m_b,sigma_b,N,n)
    # Computation of the cost matrix
    n_a = len(a)
    n_b = len(b)
    C = np.zeros((n_a,n_b))
    for i in range(n_a):
        for j in range(n_b):
            C[i][j] = np.abs(x[i]-y[j])**2
    return a,x,b,y,C