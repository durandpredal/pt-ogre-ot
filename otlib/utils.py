import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.sparse import lil_matrix
from matplotlib.animation import FuncAnimation
from IPython.display import HTML


def plot_1D_transport(a, x, b, y, P):

    fig, ax = plt.subplots(figsize=(7, 7))

    nx = len(x)
    ny = len(y)

    # Espacement entre les positions
    dx = np.min(np.diff(np.sort(x))) if nx > 1 else 1
    dy = np.min(np.diff(np.sort(y))) if ny > 1 else 1

    d = min(dx, dy)

    # Rayon maximal des cercles
    r_max = 0.5 * d

    def add_circle(x0, y0, value, color, vmax):
        if value > 0:
            radius = r_max * value/vmax
            circle = Circle((x0, y0), radius, color=color)
            ax.add_patch(circle)

    
    vmax = max(np.max(P), np.max(a), np.max(b))

    # Retourner x et shift (x,y)
    origin = min(np.min(x), np.min(y))
    x = x - origin
    y = y - origin
    x_max = np.max(x)
    x = x_max - x

    # Cercles associés à P
    for j in range(ny):
        for i in range(nx):
            add_circle(y[j], x[i], P[i,j], 'black', vmax)

    # Cercles associés à a (à gauche)
    y_left = min(y) - 1.5 * d

    for i in range(nx):
        add_circle(y_left, x[i], a[i], 'red', vmax)

    # Cercles associés à b (en haut)
    x_top = x_max + 1.5 * d

    for j in range(ny):
        add_circle(y[j], x_top, b[j], 'blue', vmax)

    # Grille
    xmin_plot = (y_left+0.8*d)
    xmax_plot = max(y)+0.5*d
    ymin_plot = -0.7*d
    ymax_plot = x_max + 0.7*d
    
    for xi in x:
        ax.hlines(xi, xmin=y_left, xmax=xmax_plot, color='gray', linestyle='--', linewidth=0.5)    
    ax.hlines(ymax_plot, xmin=xmin_plot, xmax=xmax_plot, color='black', linestyle = '-')
    ax.hlines(ymin_plot, xmin=xmin_plot, xmax=xmax_plot, color='black', linestyle = '-')

    for yj in y:
        ax.vlines(yj, ymin=ymin_plot, ymax=x_top, color='gray', linestyle='--', linewidth=0.5)
    ax.vlines(xmin_plot, ymin=ymin_plot, ymax=ymax_plot, color='black', linestyle='-')
    ax.vlines(xmax_plot, ymin=ymin_plot, ymax=ymax_plot, color='black', linestyle='-')

    # Limites et apparence
    ax.set_xlim(y_left - d, max(y) + d)
    ax.set_ylim(min(x) - d, x_top + d)

    ax.set_aspect('equal')
    ax.axis('off')

    plt.show()

def plot_2D_transport(a,x,b,y,P):
    fig, ax = plt.subplots(figsize=(8, 5))

    for i, j in np.argwhere(P > 1e-9):
        start, end = x[i], y[j]
        ax.plot([start[0], end[0]], [start[1], end[1]],
                color="gray", alpha=0.5, linewidth=60 * P[i, j])

    ax.scatter(x[:, 0], x[:, 1], s=1500 * a, color="tab:blue", label="Sources")
    ax.scatter(y[:, 0], y[:, 1], s=1500 * b, color="brown", marker="s", label="Destinations")
    ax.set(xlabel="x position", ylabel="y position")
    ax.set_aspect("equal")
    ax.legend()
    plt.show()


def plot_2D_distribution(A,x,y):
    fig, ax = plt.subplots(figsize=(7, 7))

    nx = len(x)
    ny = len(y)

    # Espacement entre les positions
    dx = np.min(np.diff(np.sort(x))) if nx > 1 else 1
    dy = np.min(np.diff(np.sort(y))) if ny > 1 else 1

    d = min(dx, dy)

    # Rayon maximal des cercles
    r_max = 0.5 * d
    vmax = np.max(A)

    def add_circle(x0, y0, value, color, vmax):
        if value > 0:
            radius = r_max * value/vmax
            circle = Circle((x0, y0), radius, color=color)
            ax.add_patch(circle)

    # Retourner y et shift (x,y)
    origin = min(np.min(x), np.min(y))
    x = x - origin
    y = y - origin
    y_max = np.max(y)
    y = y_max - y

    # Cercles associés à P
    for j in range(ny):
        for i in range(nx):
            add_circle(x[i], y[j], A[i,j], 'black', vmax)

    # Grille     
    xmin = np.min(x) - 0.7*d
    xmax = np.max(x) + 0.7*d
    ymin = np.min(y) - 0.7*d
    ymax = np.max(y) + 0.7*d

    for yi in y:
        ax.hlines(yi, xmin, xmax, color='gray', linestyle='--', linewidth=0.5)    
    ax.hlines(ymax, xmin, xmax, color='black', linestyle = '-')
    ax.hlines(ymin, xmin, xmax, color='black', linestyle = '-')

    for xj in x:
        ax.vlines(xj, ymin, ymax, color='gray', linestyle='--', linewidth=0.5)
    ax.vlines(xmin, ymin, ymax, color='black', linestyle='-')
    ax.vlines(xmax, ymin, ymax, color='black', linestyle='-')

    # Limites et apparence
    ax.set_xlim(xmin - 0.3*d, xmax + 0.3*d)
    ax.set_ylim(ymin - 0.3*d, ymax + 0.3*d)

    ax.set_aspect('equal')
    ax.axis('off')

    plt.show()


def plot_hist_marg(hist_marg):
    idx = np.arange(len(hist_marg[0]))
    plt.plot(idx, np.log(hist_marg[0]), label='Marginal violation in a')
    plt.plot(idx, np.log(hist_marg[1]), label='Marginal violation in b')
    plt.title("Marginal violation of iterate plan")
    plt.legend()
    plt.show()


def compare_hist_marg(hists_marg, list_eps):
    for k in range(len(list_eps)):
        idx = np.arange(len(hists_marg[k]))
        plt.plot(idx, np.log(hists_marg[k]), label=f"Epsilon = {list_eps[k]}")
    plt.title("Marginal violation for different epsilon")
    plt.legend()
    plt.show()


def plot_map(hist_rho, x, tau):
    plt.figure(figsize=(10, 5))

    plt.imshow(hist_rho, aspect='auto', origin='lower', extent=[x.min(), x.max(), 0, (hist_rho.shape[0]-1)*tau], cmap='hot')
    
    plt.colorbar(label="Density rho")
    plt.xlabel("x position")
    plt.ylabel("Time t")
    plt.title("Density evolution")
    plt.show()


def plot_diffusion(hist_rho, x, tau):
    fig, ax = plt.subplots()

    line, = ax.plot(x, hist_rho[0, :])

    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(hist_rho.min(), 1.1*(hist_rho.max()))

    ax.set_xlabel("Position x")
    ax.set_ylabel("Density rho")
    title = ax.set_title("t = 0")

    def update(i):
        line.set_ydata(hist_rho[i, :])
        title.set_text(f"t = {i*tau:.3f}")
        return line, title

    ani = FuncAnimation(fig,update,frames=hist_rho.shape[0], interval=100, blit=True, repeat=False)

    plt.close(fig)
    return HTML(ani.to_jshtml())


def plot_diffusion_comp(hist_rho, hist_ref, x, tau):
    fig, ax = plt.subplots()

    line1, = ax.plot(x, hist_rho[0, :], label="JKO scheme")
    line2, = ax.plot(x, hist_ref[0, :], label="Implicite scheme")

    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(min(hist_rho.min(), hist_ref.min()), 1.1*(max(hist_rho.max(),hist_ref.max())))

    ax.set_xlabel("Position x")
    ax.set_ylabel("Density rho")
    title = ax.set_title("t = 0")
    ax.legend()

    def update(i):
        line1.set_ydata(hist_rho[i, :])
        line2.set_ydata(hist_ref[i, :])
        title.set_text(f"t = {i*tau:.3f}")
        return line1, line2, title

    ani = FuncAnimation(fig,update,frames=hist_rho.shape[0], interval=100, blit=True, repeat=False)

    plt.close(fig)
    return HTML(ani.to_jshtml())


def plot_gibbs_density(V, x):
    exp_V = np.exp(-V)
    gibbs_density = exp_V / (exp_V.sum())
    print(gibbs_density.sum())
    plt.plot(x, gibbs_density)

    plt.xlim(x.min(), x.max())
    plt.ylim(gibbs_density.min(), 1.1*gibbs_density.max())
    
    plt.xlabel("Position x")
    plt.ylabel("Density rho")
    plt.title("Gibbs density")

    plt.show()
