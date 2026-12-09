import numpy as np
from scipy.special import logsumexp 
from otlib.discrete import otdiscrete_primal
import matplotlib.pyplot as plt

def sinkhorn_marg_violation(a:np.array,b:np.array,C:np.array, eps:float, prec=10**-6, iterMax= 5000, verbose = True):
    """
    Sinkhorn's algorithm with marginal violation
    a,b: mass distribution
    C: cost matrix
    eps: precision used for the stopping criterion.
    """
    i_n = np.ones_like(a)
    i_m = np.ones_like(b)

    # Initialisation
    # Gibbs kernel
    K = np.exp(-C/eps)
    # Iterates
    u = a/(K@i_m)
    v = b/(K.T@u)
    # Plan
    P = np.diag(u)@K@np.diag(v)
    # Marginal violation
    marg_a = np.linalg.norm(P@i_m-a, 1)
    marg_b = np.linalg.norm(P.T@i_n-b,1)
    marg_v = max(marg_a,marg_b)
    # Historical
    hist_marg = [[marg_a],[marg_b],[marg_v]]
    
    # Iteration
    k = 0
    while marg_v > prec and k < iterMax:
        k+=1
        # Update
        u = a/(K@v)
        v = b/(K.T@u)
        P = np.diag(u)@K@np.diag(v)
        # Marginal violation
        marg_a = np.linalg.norm(P@i_m-a, 1)
        marg_b = np.linalg.norm(P.T@i_n-b,1)
        marg_v = max(marg_a,marg_b)
        hist_marg[0].append(marg_a)
        hist_marg[1].append(marg_b)
        hist_marg[2].append(marg_v)
        if verbose:
            print(f"\rIteration {k}, marginal violation = {marg_v:.2e}", end="", flush=True)
    if verbose:
        print()
    obj = np.sum(P*C)
    return P, obj, hist_marg



def soft_min_col(A, eps):
    #exp_m_inv_eps = np.exp(-1/eps)
    # return -eps*np.log(np.sum(np.exp(-A/eps), axis=0))
    return -eps*logsumexp(-A/eps, axis = 0)

def soft_min_row(A, eps):
    #exp_m_inv_eps = np.exp(-1/eps)
    #return -eps*np.log(np.sum(np.exp(-A/eps), axis=1))
    return -eps*logsumexp(-A/eps, axis = 1)

def matrix_S(f,g,C):
    return C - (f.reshape(-1,1)+g)


def sinkhorn_log_dom(a:np.array,b:np.array,C:np.array, eps:float, prec=10**-6, iterMax = 5000, verbose = True):
    """
    Sinkhorn's algorithm with log domain version
    a,b: mass distribution
    C: cost matrix
    eps: precision used for the stopping criterion.
    """
    i_n = np.ones_like(a)
    i_m = np.ones_like(b)
    log_a = np.log(a)
    log_b = np.log(b)

    # Initialisation
    # Gibbs kernel
    K = np.exp(-C/eps)
    # Iterates
    f = eps*log_a+soft_min_row(C,eps)
    g = eps*log_b+soft_min_col(C-f.reshape(-1,1)*i_m,eps)
    # Plan
    # P = np.exp(f/eps).reshape(-1,1)*K*np.exp(g/eps)
    P = np.exp(-matrix_S(f,g,C)/eps)
    # Marginal violation
    marg_a = np.linalg.norm(P@i_m-a, 1)
    marg_b = np.linalg.norm(P.T@i_n-b,1)
    marg_v = max(marg_a,marg_b)
    # Historical
    hist_marg = [[marg_a],[marg_b],[marg_v]]
    
    # Iteration
    k = 0
    while marg_v > prec and k < iterMax:
        k +=1
        # Update
        S = matrix_S(f,g,C)
        f += soft_min_row(S,eps) + eps*log_a
        S = matrix_S(f,g,C)
        g += soft_min_col(S,eps) + eps*log_b
        # P = np.exp(f/eps).reshape(-1,1)*K*np.exp(g/eps)
        P = np.exp(-matrix_S(f,g,C)/eps)
        # Marginal violation
        marg_a = np.linalg.norm(P@i_m-a, 1)
        marg_b = np.linalg.norm(P.T@i_n-b,1)
        marg_v = max(marg_a,marg_b)
        hist_marg[0].append(marg_a)
        hist_marg[1].append(marg_b)
        hist_marg[2].append(marg_v)
        if verbose:
            print(f"\rIteration {k}, marginal violation = {marg_v:.2e}", end="", flush=True)
    if verbose:
        print()
    obj = np.sum(P*C)
    return P, obj, hist_marg



def sinkhorn_cv_eps(a,b,C,list_eps, method ="log_domain", prec=10**-6, iterMax= 5000):
    if method == "log_domain":
        solve = sinkhorn_log_dom
    if method == "classic":
        solve = sinkhorn_marg_violation

    # Resolution
    P_eps = []
    cost_eps = []
    for epsilon in list_eps:
        P, obj, hist = solve(a,b,C,epsilon,prec,iterMax, verbose=False)
        P_eps.append(P)
        cost_eps.append(obj)
    P_lp, cost_lp = otdiscrete_primal(a,b,C)


    # Plot
    fig, axs = plt.subplots(2, 1, figsize=(8, 14), sharex=True)

    rel_cost = [(cost_eps[i]-cost_lp)/cost_lp for i in range(len(list_eps))]
    rel_plan = [np.linalg.norm(P_eps[i]-P_lp)/np.linalg.norm(P_lp) for i in range(len(list_eps))]

    axs[0].plot(list_eps, rel_cost, marker="+")
    axs[0].set_title("Relative difference of entropic plan cost to exact plan")
    axs[0].grid()

    axs[1].plot(list_eps, rel_plan, marker="+")
    axs[1].set_title("Relative difference of entropic plan compare to exact plan (2-norm)")
    axs[1].grid()
    plt.show()


def cross_ratio(K):
    # log(R(K)) = max_{i,k,j,l} { log(K_ij) - log(K_kj) - log(K_il) + log(K_kl) }
    # d_j^(i,k) = log(K_ij) - log(K_kj) = -d_j^(k,i)
    # log(R(K)) = max_{i,k} [max_j {d_j^(i,k)} - min_j {d_j^(i,k)}]
    logK = np.log(K)
    n, m = K.shape

    log_R = 0.0
    for i in range(n):
        for k in range(i + 1, n):
            d = logK[i] - logK[k]
            log_R = max(log_R, np.max(d) - np.min(d))
    return np.exp(log_R)

def q(K):
    R = cross_ratio(K)
    return 1 - 1/R

def d_H(x,y):
    logx_logy = np.log(x) - np.log(y)
    return np.max(logx_logy) - np.min(logx_logy)

def sinkhorn_cv_iter(a,b,C,eps,prec=10**-6, iterMax = 5000):
    i_n = np.ones_like(a)
    i_m = np.ones_like(b)
    log_a = np.log(a)
    log_b = np.log(b)
    
    # Initialisation
    # Gibbs kernel
    K = np.exp(-C/eps)
    # Iterates
    u = a/(K@i_m)
    v = b/(K.T@u)
    # Plan
    P = np.diag(u)@K@np.diag(v)
    # Marginal violation
    marg_a = np.linalg.norm(P@i_m-a, 1)
    marg_b = np.linalg.norm(P.T@i_n-b,1)
    marg_v = max(marg_a,marg_b)
    # Historical
    hist_u = np.copy(u)
    hist_v = np.copy(v)
    
    # Iteration
    k = 0
    while marg_v > prec and k < iterMax:
        k +=1
        # Update
        u = a/(K@v)
        v = b/(K.T@u)
        P = np.diag(u)@K@np.diag(v)
        # Marginal violation
        marg_a = np.linalg.norm(P@i_m-a, 1)
        marg_b = np.linalg.norm(P.T@i_n-b,1)
        marg_v = max(marg_a,marg_b)
        hist_u = np.vstack((hist_u, u))
        hist_v = np.vstack((hist_v, v))

    # Plot
    #q_K = q(K)
    q_K = np.tanh(np.log(cross_ratio(K))/4)
    print(q_K)
    nb_iter = np.arange(k-1)

    fig, axs = plt.subplots(2, 1, figsize=(8, 14), sharex=True)

    d_H_u = [d_H(hist_u[k], hist_u[-1]) for k in nb_iter]
    axs[0].semilogy(nb_iter, d_H_u , marker="+", label="d(u(k), u*)")
    axs[0].semilogy(nb_iter, q_K**(2*nb_iter) * d_H_u[0], label="q^2k * d(u(0),u*)", linestyle="--")
    axs[0].set_title(f"Succesive hilbert metric on iterate u with eps={eps}")
    axs[0].grid()
    axs[0].legend()
    
    d_H_v = [d_H(hist_v[k], hist_v[-1]) for k in nb_iter]
    axs[1].semilogy(nb_iter, d_H_v , marker="+", label="d(v(k), v*)")
    axs[1].semilogy(nb_iter, q_K**(2*nb_iter) * d_H_v[0], label="q^2k * d(v(0),v*)", linestyle="--")
    axs[1].set_title(f"Succesive hilbert metric on iterate v with eps={eps}")
    axs[1].grid()
    axs[1].legend()    

    plt.show()



def sinkhorn_2D_grid(A,B,eps:float, prec=10**-6, iterMax = 5000, verbose=True):
    N,M = A.shape

    idx_x = np.arange(N)
    Cx = (idx_x[:, None] - idx_x[None, :])**2
    Kx = np.exp(-Cx/  eps)

    idx_y = np.arange(M)
    Cy = (idx_y[:, None] - idx_y[None, :])**2
    Ky = np.exp(-Cy /  eps)

    # Iterates
    U = A/(Kx@np.ones_like(A)@Ky)
    KxUKy = Kx@U@Ky
    V = B/ KxUKy
    KxVKy = Kx@V@Ky
    # Plan
    # P = np.diag(u)@K@np.diag(v)
    # Marginal violation
    marg_a = np.sum(np.abs(U*KxVKy-A))
    marg_b = np.sum(np.abs(KxUKy*V-B))
    marg_v = max(marg_a,marg_b)
    # Historical
    hist_marg = [[marg_a],[marg_b],[marg_v]]
    
    # Iteration
    k = 0
    while marg_v > prec and k < iterMax:
        k+=1
        # Update
        U = A/KxVKy
        KxUKy = Kx@U@Ky
        V = B/ KxUKy
        KxVKy = Kx@V@Ky
        #P = np.diag(u)@K@np.diag(v)
        # Marginal violation
        marg_a = np.sum(np.abs(U*KxVKy-A))
        marg_b = np.sum(np.abs(KxUKy*V-B))
        marg_v = max(marg_a,marg_b)
        hist_marg[0].append(marg_a)
        hist_marg[1].append(marg_b)
        hist_marg[2].append(marg_v)
        if verbose:
            print(f"\rIteration {k}, marginal violation = {marg_v:.2e}", end="", flush=True)
    if verbose:
        print()
    
    obj = np.sum((U@Ky) * ((Kx*Cx)@V)) + np.sum((U@(Ky*Cy)) * (Kx@V))
    return (U,V), obj, hist_marg


def sinkhorn_2D_cv_eps(A,B,list_eps:list[float], prec=10**-6, iterMax = 5000):

    # Resolution
    cost_eps = []
    for epsilon in list_eps:
        (U,V), obj, hist = sinkhorn_2D_grid(A,B,epsilon,prec,iterMax, verbose=False)
        cost_eps.append(obj)

    # Plot
    fig, axs = plt.subplots(1, 1, figsize=(8, 7), sharex=True)

    cost_min = min(cost_eps)
    rel_cost = [(cost_eps[i]-cost_min)/cost_min for i in range(len(list_eps))]

    axs.plot(list_eps, rel_cost, marker="+")
    axs.set_title("Relative difference of entropic plan cost to min cost")
    axs.grid()

    plt.show()