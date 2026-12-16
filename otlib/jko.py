import numpy as np
from copy import deepcopy


def prox_F_KL(z, sigma, V):
    i = np.ones_like(z)
    return np.exp(-sigma/(sigma+1)*(V+i)) * z**(1/(1+sigma))

def gen_sinkhorn(rho, xi, sigma, V, prec, iterMax):
    
    # Initialisation
    i_n = np.ones_like(rho)
    xi_b = xi@i_n
    a = prox_F_KL(xi_b, sigma, V) / xi_b
    b = rho / (xi.T@a)
    # Plan
    P = np.diag(a)@xi@np.diag(b)
    # Marginal violation
    marg_rho = np.linalg.norm(P.T@i_n-rho, 1)
    err = np.linalg.norm(P.sum(axis =1) - prox_F_KL(xi @ b, sigma, V), 1)
    # Iteration
    k = 0
    while err > prec and k < iterMax:
        k+=1
        # Update
        xi_b = xi@b
        a = prox_F_KL(xi_b, sigma, V) / xi_b
        b = rho / (xi.T@a)
        P = np.diag(a)@xi@np.diag(b)
        # Marginal violation
        err = np.linalg.norm(P.sum(axis =1) - prox_F_KL(xi @ b, sigma, V), 1)
    if k == iterMax:
        print("Maximal number of iteration reached")
    return P, k


def jko(rho_0, C, V, tau, eps, nb_step = 1000, prec=10**-9, iterMax=5000, verbose=True):
    # Constant of the problem
    xi = np.exp(-C/eps)
    sigma = 2*tau/eps

    rho = deepcopy(rho_0)
    hist_rho = np.copy(rho_0)
    inner_iter = []

    for k in range(nb_step):
        pi, l  = gen_sinkhorn(rho, xi, sigma, V, prec, iterMax)
        rho = np.sum(pi, axis = 1)
        hist_rho = np.vstack((hist_rho, rho))
        inner_iter.append(l)
        if verbose:
                print(f"\rIteration {k}", end="", flush=True)
    if verbose:
        print()

    return hist_rho, inner_iter     
