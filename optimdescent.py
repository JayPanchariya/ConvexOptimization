import numpy as np
import matplotlib.pyplot as plt
import time
import optimization as opt
import FunOpt as f

def compare_for_x0(critfun, x0, methods, p, tolG=1e-8):
    all_hist = {}
    xvals, names = [], []
    for m in methods:
        opts = opt.option(m, "armijo", 1e-3, 0.75, tolG)
        xh, res = optimdescent(critfun, p, opts, x0)
        all_hist[m] = {"f": np.array(res.crit), "g": np.array(res.grad),
                       "iters": len(res.crit)-1, "time_ms": res.temp}
        xvals.append(np.array(res.xval))
        names.append(m.upper())
    return all_hist, xvals, names

def plot_curves(all_hist, title_suffix=""):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    for name,h in all_hist.items():
        plt.semilogy(h["f"], label=name)
    plt.xlabel("Iteration"); plt.ylabel("f(x_k)")
    plt.title("Objective (log)"+title_suffix); plt.legend()

    plt.subplot(1,2,2)
    for name,h in all_hist.items():
        plt.semilogy(h["g"], label=name)
    plt.xlabel("Iteration"); plt.ylabel("||∇f(x_k)||")
    plt.title("Gradient norm (log)"+title_suffix); plt.legend()
    plt.tight_layout(); plt.show()

def print_table(all_hist, header):
    print(header)
    print("{:<22s} {:>8s} {:>12s}".format("Method","Iters","Time (ms)"))
    for name,h in all_hist.items():
        print("{:<22s} {:>8d} {:>12.2f}".format(name, h["iters"], h["time_ms"]))

def optimdescent(critfun, params, options, x0):
    result = opt.Result()
    count = 0
    Hk = np.eye(len(x0))
    gPrev = None
    dPrev = None
    x = x0.copy()
    f_val = critfun.fun(x)
    g = critfun.gfun(x)
    t0 = time.time()

    while count < params.maxItr:
        if np.linalg.norm(g) < options.TolG:
            result.stop = "TolG"
            break

        m = options.method.lower()
        if m == "gradient":
            d = options.gradient(g)

        elif m == "conjugate":
            d = options.d_CG(g, gPrev, dPrev, count)

        elif m == "newton":
            H = critfun.hfun(x)
            d = options.newton(g, H)

        elif m == "bfgs":
            d = -Hk @ g

        elif m == "gauss-newton":
            J = f.jacobian(x)
            r = f.residuals(x)
            d = -np.linalg.solve(J.T @ J, J.T @ r)

        elif m == "levenberg":
            if not hasattr(options, "_lm_lam"):
                options._lm_lam = 1e-2
            lam = options._lm_lam
            J = f.jacobian(x)
            r = f.residuals(x)
            p = -np.linalg.solve(J.T @ J + lam*np.eye(2), J.T @ r)
            f0 = float((r.T @ r))
            x_try = x + p
            f_try = float((f.residuals(x_try).T @ f.residuals(x_try)))
            if f_try < f0:
                d = p
                options._lm_lam = max(lam*0.2, 1e-12)
            else:
                d = p
                options._lm_lam = lam*10.0

        else:
            raise ValueError("unknown method")

        if options.step.lower() == "fixed":
            a = params.alpha
        else:
            # use your FunOpt Armijo (simple & consistent)
            a = f.armijo_descent(x, d, f_val, g, options.constant, options.beta)

        if m == "bfgs":
            x_new, f_val, gNew, Hk = options.d_BFGS(x, g, Hk, a, critfun)
        else:
            x_new = x + a * d
            f_val = critfun.fun(x_new)
            gNew = critfun.gfun(x_new)

        gPrev = g
        dPrev = d
        g = gNew
        x = x_new

        result.iter.append(count)
        result.crit.append(f_val)
        result.grad.append(float(np.linalg.norm(g)))
        result.xval.append(x.squeeze())
        count += 1

    result.temp = (time.time() - t0) * 1e3
    return x, result

if __name__=='__main__':
    x0_list = [np.array([[-2.0],[1.0]]), np.array([[1.8],[3.0]])]
    critfun = f
    p = opt.params(0.01, 0.75, 10000)
    methods = ["gradient","conjugate","newton","bfgs","gauss-newton","levenberg"]

    for x0 in x0_list:
        H, xvals, names = compare_for_x0(critfun, x0, methods, p, tolG=1e-8)
        plot_curves(H, title_suffix=f"  (x0 = [{x0[0,0]:.2f}, {x0[1,0]:.2f}]^T)")
        print_table(H, header=f"\nSummary for x0 = [{x0[0,0]}, {x0[1,0]}]^T")
        f.plot_rosenbrock_with_trajectories(xvals, names)



# def optimdescent(critfun, params, options, x0):
    
#     # result = opt.Result()
#     print(params.alpha)
#     # while
#     result = opt.Result()
#     count =0
    
#     t0=time.time()
#     while count<params.maxItr: 
#         x= x0 + params.alpha*options.gradient(f.gfun(x0))
#         norm=np.linalg.norm(f.gfun(x))
#         result.iter.append(count)
#         result.crit.append(f.fun(x))
#         result.grad.append(norm)
#         result.xval.append(x.squeeze())
        
#         if norm<options.TolG:
#            result.stop=options.TolG 
#            result.temp= (time.time()-t0)*1e3
#            xh=x
#            print('xh is:',xh)
#            break 
            
#         x0=x    
#         count+=1  
        
#     return xh,result  


# if __name__ == '__main__':
#     x0=np.array([[-2.0, 1.0]]).T
#     print(x0.shape)
#     critfun= f
#     params = opt.params(0.01, 1, 10000)
#     options=opt.option("gredient","fixed","armizo",'beta',10e-8)
#     xh,result = optimdescent(critfun, params, options, x0)

#     print(result.temp)    
#     f.plot_rosenbrock_with_trajectory(np.array(result.xval), "Gradient Descent")
    
#     plt.figure()
#     plt.plot(result.iter,result.grad,label='GD')
#     plt.legend()
#     plt.show()