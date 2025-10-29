# sensor.py
import numpy as np
import matplotlib.pyplot as plt

# Data (Table 1)
E = np.array([5013, 2415, 1558, 1000, 820, 621, 433, 201, 105,  55], dtype=float)
R = np.array([0.141, 0.329, 0.525, 0.970, 1.140, 1.511, 2.362, 5.224, 12.826, 25.512], dtype=float)


def residuals(x):
    a, b = float(x[0,0]), float(x[1,0])
    t = E**(-b)                     
    r = R - a*t                      
    return r.reshape(-1,1)

def jacobian(x):
    a, b = float(x[0,0]), float(x[1,0])
    t = E**(-b)
    lnE = np.log(E)
    J = np.column_stack([-t, a*lnE*t])
    return J.astype(float)

def fun(x):
    r = residuals(x)
    return 0.5*float(r.T@r)

def gfun(x):
    r = residuals(x)
    J = jacobian(x)
    g = J.T@r
    return g

def hfun(x):
    a, b = float(x[0,0]), float(x[1,0])
    r = residuals(x).reshape(-1)
    t = E**(-b)
    lnE = np.log(E)
    J = jacobian(x)
    H_gn = J.T@J
    H_acc = np.array([[ np.sum(r*0.0),
                        np.sum(r*lnE*t)],
                      [ np.sum(r*lnE*t),
                       -np.sum(r*a*(lnE**2)*t)]], dtype=float)
    return H_gn + H_acc


def model_R(Evals, a, b):
    return a * (Evals**(-b))

def plot_sensor_fit(critfun, x_end):
    a, b = float(x_end[0,0]), float(x_end[1,0])
    try:
        # if your sensor.py exposes E,R,model_R:
        import sensor as Fs
        E_plot = np.linspace(Fs.E.min()*0.8, Fs.E.max()*1.2, 400)
        R_fit  = a * (E_plot ** (-b))
        plt.figure(figsize=(6,4))
        plt.loglog(Fs.E, Fs.R, 'o', label='data')
        plt.loglog(E_plot, R_fit, '-', label=f'fit: a={a:.5f}, b={b:.5f}')
        plt.xlabel('E (lux)'); plt.ylabel('R (KΩ)'); plt.legend(); plt.tight_layout(); plt.show()
    except Exception:
        pass

def plot_log_f0_levels(a_min=0.0, a_max=4.0, b_min=0.0, b_max=2.0, step=0.01):
    """Draw the level sets of log(f0(a,b)) for the sensor model."""
    a_grid = np.arange(a_min, a_max + step, step)
    b_grid = np.arange(b_min, b_max + step, step)
    A, B = np.meshgrid(a_grid, b_grid, indexing="xy")

    Z = np.empty_like(A, dtype=float)
    eps = 1e-16
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            x = np.array([[A[i, j]], [B[i, j]]], dtype=float)
            f0 = fun(x)
            Z[i, j] = np.log(max(f0, eps))

    plt.figure(figsize=(7, 6))
    cs = plt.contourf(A, B, Z, levels=50, cmap="viridis")
    plt.contour(A, B, Z, colors='k', linewidths=0.4, alpha=0.4)
    plt.xlabel(r"$a$")
    plt.ylabel(r"$b$")
    plt.title(r"Level sets of $\log f_0(a,b)$")
    plt.colorbar(cs, shrink=0.85, label=r"$\log f_0$")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_log_f0_levels()   
    