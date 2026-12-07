import numpy as np
from numpy.random import rand, multivariate_normal, exponential

def generate_grid(method:str, N:int, parameter:list, seed = 1):
    np.random.default_rng(seed)
    
    if method == "random":
        R = rand(N,N)
        return R/(R.sum())

    if method == "gaussian":
        # parameter = [mean, Sigma]
        mean = parameter[0] # 2D scaler
        Sigma = parameter[1]  # 2x2 matrix
        inv_Sigma = np.linalg.inv(Sigma)
        X, Y = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
        R = np.exp(-(inv_Sigma[0, 0]*(X-mean[0])**2+ 2*inv_Sigma[0, 1]*(X-mean[0])*(Y-mean[1])+ inv_Sigma[1, 1]*(Y-mean[1])**2))
        return R/(R.sum())

    if method == "mixed_gaussian":
        # parameter = [mean_list, cov_list, weight_list]
        # if cov_list is a matrix, then we use the same covariance for all the gaussian.
        # if weight is not given, use uniform weight
        mean_list = parameter[0]
        cov_list = parameter[1]
        if len(parameter) == 2:
            weight_list = 1/N * np.ones(N)
        else:
            weight_list = parameter[2]
        
        R = np.sum([weight_list[i]*multivariate_normal(mean_list[i], cov_list[i], (N,N)) for i in range(len(mean_list))])
        return R/(R.sum())

    if method == "exponetial":
        # parameter = [scale]
        scale = parameter[0]
        R = exponential(scale, size=(N,N))
        return R/(R.sum())

    else:
        print("A such method is not implemented. Return a random distribution")
        R = rand(N,N)
        return R/(R.sum())



def mass_grid(N, method_A, method_B, parameter_A = [], parameter_B = [], seed = 1):
    A = generate_grid(method_A,N,parameter_A,seed)
    B = generate_grid(method_B,N,parameter_B,seed)
    return A,B