# sensor_compare_fixed.py
import numpy as np
import matplotlib.pyplot as plt
import optimization as opt
import sensor as Fs

def run_once(critfun, x0, mlist, alpha=0.01, beta=0.75, maxItr=5000, tolG=1e-8):
    P = opt.params(alpha, beta, maxItr)
    trajs, names = [], []
    for m in mlist:
        O = opt.option(m, "fixed", 1e-3, 0.75, tolG)
        x = x0.copy()
        f0 = critfun.fun(x); g = critfun.gfun(x)
        xs = [x.squeeze()]
        it = 0
        while it < P.maxItr and np.linalg.norm(g) > O.TolG:
            if m == "gradient":
                d = O.gradient(g)
            elif m == "conjugate":
                # Fletcher–Reeves with fixed step
                if it == 0: d = -g
                else:
                    beta_fr = float((g.T@g)/(g_prev.T@g_prev))
                    d = -g + beta_fr*d_prev
            elif m == "newton":
                H = critfun.hfun(x); d = -np.linalg.solve(H, g)
            elif m == "bfgs":
                if it == 0: Hk = np.eye(2)
                d = -Hk @ g
            elif m == "gauss-newton":
                J = critfun.jacobian(x); r = critfun.residuals(x)
                d = -np.linalg.solve(J.T@J, J.T@r)
            elif m == "levenberg":
                if it == 0: lam = 1e-2
                J = critfun.jacobian(x); r = critfun.residuals(x)
                d = -np.linalg.solve(J.T@J + lam*np.eye(2), J.T@r)
            else:
                raise ValueError("unknown method")
            x_new = x + P.alpha * d
            f0 = critfun.fun(x_new); g_new = critfun.gfun(x_new)
            if m == "bfgs":
                s = x_new - x; y = g_new - g
                ys = float(y.T@s)
                if ys > 0:
                    I = np.eye(2); r = 1.0/ys
                    Hk = (I - r*s@y.T) @ Hk @ (I - r*y@s.T) + r*s@s.T
            if m == "conjugate":
                d_prev = d.copy()
                g_prev = g.copy()
            if m == "levenberg":
                lam = max(1e-12, 0.2*lam) if float((r.T@r)) > float((critfun.residuals(x_new).T @ critfun.residuals(x_new))) else 10.0*lam
            x = x_new; g = g_new; it += 1
            xs.append(x.squeeze())
        trajs.append(np.array(xs))
        names.append(m.upper())
    return trajs, names

def plot_log_levels_with_trajs(trajs, names):
    # from sensor import plot_log_f0_levels
    # draw level sets first
    a_min,a_max = 0.0,4.0; b_min,b_max = 0.0,2.0
    a_grid = np.arange(a_min, a_max+0.01, 0.01)
    b_grid = np.arange(b_min, b_max+0.01, 0.01)
    A,B = np.meshgrid(a_grid, b_grid, indexing="xy")
    Z = np.empty_like(A, dtype=float)
    eps = 1e-16
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            x = np.array([[A[i,j]],[B[i,j]]], dtype=float)
            f0 = Fs.fun(x)
            Z[i,j] = np.log(max(f0, eps))
    fig,ax = plt.subplots(figsize=(7,6))
    cs = ax.contourf(A,B,Z,levels=50,cmap="viridis")
    ax.contour(A,B,Z,colors='k',linewidths=0.4,alpha=0.4)
    for traj,name in zip(trajs,names):
        ax.plot(traj[:,0], traj[:,1], '.-', ms=3, lw=1.0, label=name)
        ax.scatter(traj[0,0], traj[0,1], c='lime', s=25)
        ax.scatter(traj[-1,0], traj[-1,1], c='red', s=25)
    ax.set_xlim(a_min,a_max); ax.set_ylim(b_min,b_max)
    ax.set_xlabel(r"$a$"); ax.set_ylabel(r"$b$")
    ax.set_title(r"Trajectories on $\log f_0(a,b)$ levels (fixed step)")
    plt.colorbar(cs, ax=ax, shrink=0.85, label=r"$\log f_0$")
    ax.legend(); plt.tight_layout(); plt.show()

if __name__=="__main__":
    x0_list = [np.array([[0.05],[0.2]]), np.array([[5.0],[1.5]])]
    methods = ["gradient","conjugate","newton","bfgs","gauss-newton","levenberg"]
    alpha = 0.01  # fixed step size
    for x0 in x0_list:
        trajs, names = run_once(Fs, x0, methods, alpha=alpha, beta=0.75, maxItr=1000, tolG=1e-8)
        plot_log_levels_with_trajs(trajs, names)


# import numpy as np
# import matplotlib.pyplot as plt
# import time
# import optimization as opt
# import FunOpt as f            # keep for classes if you need, but not for Armijo
# import sensor as Fs           # << using sensor criteria here

# def compare_for_x0(critfun, x0, methods, p, tolG=1e-8):
#     all_hist = {}
#     xvals, names = [], []
#     for m in methods:
#         opts = opt.option(m, "armijo", 1e-3, 0.75, tolG)
#         xh, res = optimdescent(critfun, p, opts, x0)
#         all_hist[m] = {
#             "f": np.array(res.crit),
#             "g": np.array(res.grad),
#             "iters": len(res.crit)-1,
#             "time_ms": res.temp,
#             "x_end": xh,
#         }
#         xvals.append(np.array(res.xval))
#         names.append(m.upper())
#     return all_hist, xvals, names

# def plot_curves(all_hist, title_suffix=""):
#     plt.figure(figsize=(12,4))
#     plt.subplot(1,2,1)
#     for name,h in all_hist.items():
#         plt.semilogy(h["f"], label=name)
#     plt.xlabel("Iteration"); plt.ylabel("f(x_k)")
#     plt.title("Objective (log)"+title_suffix); plt.legend()

#     plt.subplot(1,2,2)
#     for name,h in all_hist.items():
#         plt.semilogy(h["g"], label=name)
#     plt.xlabel("Iteration"); plt.ylabel("||∇f(x_k)||")
#     plt.title("Gradient norm (log)"+title_suffix); plt.legend()
#     plt.tight_layout(); plt.show()

# def print_table(all_hist, header):
#     print(header)
#     print("{:<22s} {:>8s} {:>12s}".format("Method","Iters","Time (ms)"))
#     for name,h in all_hist.items():
#         print("{:<22s} {:>8d} {:>12.2f}".format(name, h["iters"], h["time_ms"]))

# def armijo_descent_local(critfun, x, d, f_val, g, c, b):
#     a = 1.0
#     while True:
#         xk = x + a*d
#         fk = critfun.fun(xk)
#         if fk <= f_val + c*a*float(g.T @ d):
#             return a
#         a *= b

# def optimdescent(critfun, params, options, x0):
#     result = opt.Result()
#     count = 0
#     Hk = np.eye(len(x0))
#     gPrev = None
#     dPrev = None
#     x = x0.copy()
#     f_val = critfun.fun(x)
#     g = critfun.gfun(x)
#     # log the initial point
#     result.iter.append(count)
#     result.crit.append(f_val)
#     result.grad.append(float(np.linalg.norm(g)))
#     result.xval.append(x.squeeze())

#     t0 = time.time()
#     while count < params.maxItr:
#         if np.linalg.norm(g) < options.TolG:
#             result.stop = "TolG"
#             break

#         m = options.method.lower()
#         if m == "gradient":
#             d = options.gradient(g)
#         elif m == "conjugate":
#             d = options.d_CG(g, gPrev, dPrev, count)
#         elif m == "newton":
#             H = critfun.hfun(x)
#             d = options.newton(g, H)
#         elif m == "bfgs":
#             d = -Hk @ g
#         elif m == "gauss-newton":
#             J = critfun.jacobian(x)
#             r = critfun.residuals(x)
#             d = -np.linalg.solve(J.T @ J, J.T @ r)
#         elif m == "levenberg":
#             if not hasattr(options, "_lm_lam"):
#                 options._lm_lam = 1e-2
#             lam = options._lm_lam
#             J = critfun.jacobian(x)
#             r = critfun.residuals(x)
#             p = -np.linalg.solve(J.T @ J + lam*np.eye(2), J.T @ r)
#             f0 = float(r.T @ r)
#             x_try = x + p
#             f_try = float((critfun.residuals(x_try).T @ critfun.residuals(x_try)))
#             if f_try < f0:
#                 d = p
#                 options._lm_lam = max(lam*0.2, 1e-12)
#             else:
#                 d = p
#                 options._lm_lam = lam*10.0
#         else:
#             raise ValueError("unknown method")

#         # IMPORTANT: use Armijo with THE SAME critfun
#         a = params.alpha if options.step.lower()=="fixed" else \
#             armijo_descent_local(critfun, x, d, f_val, g, options.constant, options.beta)

#         if m == "bfgs":
#             x_new, f_val, gNew, Hk = options.d_BFGS(x, g, Hk, a, critfun)
#         else:
#             x_new = x + a * d
#             f_val = critfun.fun(x_new)
#             gNew = critfun.gfun(x_new)

#         gPrev = g
#         dPrev = d
#         g = gNew
#         x = x_new
#         count += 1

#         # log after update
#         result.iter.append(count)
#         result.crit.append(f_val)
#         result.grad.append(float(np.linalg.norm(g)))
#         result.xval.append(x.squeeze())

#     result.temp = (time.time() - t0) * 1e3
#     return x, result

# if __name__=='__main__':
#     # positive starts for sensor model R(E)=a E^{-b}
#     x0_list = [np.array([[0.05],[0.2]]), np.array([[5.0],[1.5]])]
#     critfun = Fs
#     p = opt.params(0.05, 0.75, 10000)
#     methods = ["gradient","conjugate","newton","bfgs","gauss-newton","levenberg"]

#     for x0 in x0_list:
#         H, xvals, names = compare_for_x0(critfun, x0, methods, p, tolG=1e-8)
#         plot_curves(H, title_suffix=f"  (x0 = [{x0[0,0]:.2f}, {x0[1,0]:.2f}]^T)")
#         print_table(H, header=f"\nSummary for x0 = [{x0[0,0]}, {x0[1,0]}]^T")

#         # pick best by final objective and plot the fit
#         best_name, best_hist = min(H.items(), key=lambda kv: kv[1]["f"][-1])
#         x_best = best_hist["x_end"]
#         Fs.plot_sensor_fit(critfun, x_best)
