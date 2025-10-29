import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker, cm

def fun(x):
    x1= x[0][0]
    x2= x[1][0]
    return 2*(x2 - x1**2)**2 + (1 - x1)**2

def gfun(x):
    x1= x[0][0]
    x2= x[1][0]
    g11 = -8*x1*(x2 - x1**2) + 2*(x1 - 1)
    g21 = 4*(x2 - x1**2)
    return np.array([[g11],[g21]])

def hfun(x):
    x1= x[0][0]
    x2= x[1][0]
    H11 = 24*x1**2 - 8*x2 + 2
    H12 = -8*x1
    H22 = 4
    return np.array([[H11,H12],[H12,H22]])

def plot_rosenbrock_with_trajectory(xval, name ):
    x1 = np.linspace(-4, 4, 161)
    x2 = np.linspace(-5, 20, 501)
    X, Y = np.meshgrid(x1, x2)
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i,j] = fun(np.array([[X[i,j]],[Y[i,j]]]))
    fig, ax = plt.subplots(figsize=(7, 6))
    CS = ax.contourf(X, Y, Z, levels=100, locator=ticker.LogLocator(), cmap=cm.PuBu_r)
    ax.contour(X, Y, Z, colors='black', linewidths=0.4, alpha=0.5)
    xval = np.asarray(xval).reshape(-1, 2)
    ax.plot(xval[:, 0], xval[:, 1], 'r.-', markersize=2, linewidth=1.2, label=name)
    ax.scatter(xval[0, 0], xval[0, 1], c='lime', s=30, label='Start')
    ax.scatter(xval[-1, 0], xval[-1, 1], c='red', s=30, label='End')
    ax.set_title(name)
    ax.set_xlabel('$x_1$')
    ax.set_ylabel('$x_2$')
    plt.colorbar(CS, ax=ax, shrink=0.8)
    ax.legend()
    plt.tight_layout()
    plt.show()

def armijo_step(x,d,f,g,c,b):
    alpha=1.0
    while True:
        xk=x+alpha*d
        fk=fun(xk)
        if fk<=f+c*alpha*(g.T@d):
            return alpha
        alpha*=b

def run_method(x0, method, tolG=1e-8, maxIter=10000, b=0.75, c=0.001):
    x=x0.copy()
    f=fun(x)
    g=gfun(x)
    Hk=np.eye(2)
    traj=[x.copy()]
    d=-g/np.linalg.norm(g)
    count=0
    g_prev=g.copy()
    while count<maxIter:
        if np.linalg.norm(g)<tolG:
            break
        if method=="steepest":
            d=-g/np.linalg.norm(g)
        elif method=="conjugate":
            if count==0:
                d=-g
            else:
                beta=float((g.T@g)/(g_prev.T@g_prev))
                d=-g+beta*d
        elif method=="newton":
            H=hfun(x)
            d=-np.linalg.solve(H,g)
        elif method=="bfgs":
            d=-Hk@g
        else:
            raise ValueError("Unknown method")
        f=fun(x)
        a=armijo_step(x,d,f,g,c,b)
        x_new=x+a*d
        g_new=gfun(x_new)
        if method=="bfgs":
            s=x_new-x
            y=g_new-g
            rho=float(1.0/((y.T@s)))
            I=np.eye(2)
            Hk=(I - rho*s@y.T)@Hk@(I - rho*y@s.T) + rho*s@s.T
        g_prev=g
        g=g_new
        x=x_new
        traj.append(x.copy())
        count+=1
    traj=np.hstack(traj).T
    print(f"{method.upper()} → iter:{count}, x_opt:{x.T}")
    plot_rosenbrock_with_trajectory(traj,f"{method.upper()} (Armijo line search)")

if __name__== "__main__":
    x0=np.array([[-2.0],[1.0]])
    for m in ["steepest","conjugate","newton","bfgs"]:
        run_method(x0,m)


    