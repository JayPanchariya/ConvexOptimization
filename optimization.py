import numpy as np

class option:
    def __init__(self, method, step, constant, beta, TolG):
        self.method = method
        self.step = step
        self.constant = constant
        self.beta = beta
        self.TolG = TolG

    def gradient(self, g):
        n = np.linalg.norm(g)
        return -g if n == 0 else -g / n

    def d_CG(self, g, g_prev, d_prev, count):
        if count == 0 or g_prev is None or d_prev is None:
            return -g
        den = float(g_prev.T @ g_prev)
        beta = 0.0 if den == 0.0 else float((g.T @ g) / den)
        return -g + beta * d_prev

    def newton(self, g, H):
        return -np.linalg.solve(H, g)

    def d_BFGS(self, xPrev, gPrev, HPrev, a, critfun):
        I = np.eye(len(xPrev))
        dPrev = -HPrev @ gPrev
        xCurr = xPrev + a * dPrev
        fCurr = critfun.fun(xCurr)
        gCurr = critfun.gfun(xCurr)
        yPrev = gCurr - gPrev
        sPrev = xCurr - xPrev
        ys = float(yPrev.T @ sPrev)
        if ys <= 0:
            return xCurr, fCurr, gCurr, HPrev
        r = 1.0 / ys
        HCurr = (I - r * sPrev @ yPrev.T) @ HPrev @ (I - r * yPrev @ sPrev.T) + r * sPrev @ sPrev.T
        return xCurr, fCurr, gCurr, HCurr
    
    

class Result:
    def __init__(self):
        self.iter = []
        self.crit = []
        self.grad = []
        self.temp = None
        self.stop = None
        self.xval = []


class params:
    def __init__(self, alpha, beta, maxItr):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.maxItr = int(maxItr)


    
    # def d_BFGS(xPrev,gPrev,HPrev,a):
    #     I=np.eye(len(xPrev))
    #     dPrev=-(HPrev).dot(gPrev)
    #     xCurr=xPrev+a*dPrev
    #     gCurr=gfun(xCurr[0],xCurr[1])
    #     fCurr=fun(xCurr[0],xCurr[1])
    #     yPrev=gCurr-gPrev
    #     sPrev=xCurr-xPrev
    #     RPrev=(yPrev.T).dot(sPrev)
    #     RPrev=RPrev.squeeze()
    #     rPrev=1/RPrev
    #     vecPrev=(rPrev)*(yPrev).dot(sPrev.T)
    #     vPrev=I-vecPrev
    #     hPrev=(vPrev.T).dot(HPrev).dot(vPrev)
    #     resPrev=rPrev*(sPrev).dot(sPrev.T)
    #     HCurr=hPrev+resPrev
    #     return xCurr,fCurr,gCurr,HCurr


class Result:
    def __init__(self):
        self.iter = []  
        self.crit = []  
        self.grad = []    
        self.temp = None
        self.stop = None  
        self.xval = [] 

class params:
    def __init__(self,alpha,beta, maxItr):
        self.alpha = alpha
        self.beta = beta
        self.maxItr=maxItr
        
        
