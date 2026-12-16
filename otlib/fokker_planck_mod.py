import pde
import numpy as np
from otlib.utils import plot_diffusion, plot_map


class FokkerPlanckPDE(pde.PDEBase):

    def __init__(self, V, sigma):
        super().__init__()
        self.sigma = sigma
        self.gradV = V.gradient(bc="auto_periodic_neumann")

    def evolution_rate(self, rho, t=0):
        # Flux computation
        flux = (rho * self.gradV + self.sigma * rho.gradient(bc="auto_periodic_neumann"))

        # Flix divergence
        return flux.divergence(bc={"x-": {"value": 0}, "x+": {"value": 0}})


def implicite_solver(rho0, V, x, tau, nb_step = 1000, sigma=1, maxiter=500, prec=10**-9):

    grid = pde.CartesianGrid([[x.min(), x.max()]], [len(rho0)])
    rho0_field = pde.ScalarField(grid, rho0)
    V_field = pde.ScalarField(grid,V)

    eq = FokkerPlanckPDE(V_field, sigma)

    storage = pde.MemoryStorage()
    result = eq.solve(rho0_field, t_range=tau*nb_step, dt=tau, solver="implicit", backend="numpy", 
                      maxiter=maxiter, maxerror=prec, tracker=["progress",storage.tracker(tau)]
    )

    hist_rho = np.array(storage.data)
    return hist_rho