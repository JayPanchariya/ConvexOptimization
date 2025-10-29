import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker, cm

def fun(x):
    x1=x[0][0]; x2=x[1][0]
    return 2*(x2 - x1**2)**2 + (1 - x1)**2

def gfun(x):
    x1=x[0][0]; x2=x[1][0]
    g11=-8*x1*(x2 - x1**2) + 2*(x1 - 1)
    g21= 4*(x2 - x1**2)
    return np.array([[g11],[g21]])

def hfun(x):
    x1=x[0][0]; x2=x[1][0]
    H11=24*x1**2 - 8*x2 + 2
    H12=-8*x1
    H22=4
    return np.array([[H11,H12],[H12,H22]])

def residuals(x):
        x1, x2 = x[0,0], x[1,0]
        r1 = (2.0**0.5)*(x2 - x1**2)
        r2 = 1.0 - x1
        return np.array([[r1],[r2]])

def jacobian(x):
    x1, x2 = x[0,0], x[1,0]
    return np.array([[-2.0*(2.0**0.5)*x1, (2.0**0.5)],[-1.0,0.0]])



def d_BFGS(xPrev,gPrev,HPrev,a):
    I=np.eye(len(xPrev))
    dPrev=-(HPrev@gPrev)
    xCurr=xPrev+a*dPrev
    fCurr=fun(xCurr)
    gCurr=gfun(xCurr)
    yPrev=gCurr-gPrev
    sPrev=xCurr-xPrev
    ys=float(yPrev.T@sPrev)
    if ys<=0:
        return xCurr,fCurr,gCurr,HPrev
    r=1.0/ys
    HCurr=(I - r*sPrev@yPrev.T)@HPrev@(I - r*yPrev@sPrev.T) + r*sPrev@sPrev.T
    return xCurr,fCurr,gCurr,HCurr

def plot_rosenbrock_with_trajectories(xvals_list, names):
    x1 = np.linspace(-4, 4, 161)
    x2 = np.linspace(-5, 20, 501)
    X, Y = np.meshgrid(x1, x2)
    Z = 2*(Y - X**2)**2 + (1 - X)**2

    fig, ax = plt.subplots(figsize=(7, 6))
    CS = ax.contourf(X, Y, Z, levels=100, locator=ticker.LogLocator(), cmap=cm.PuBu_r)
    ax.contour(X, Y, Z, colors='black', linewidths=0.4, alpha=0.5)

    for xval, name in zip(xvals_list, names):
        xv = np.asarray(xval).reshape(-1, 2)
        ax.plot(xv[:, 0], xv[:, 1], '.-', markersize=2, linewidth=1.2, label=name)
        ax.scatter(xv[0, 0], xv[0, 1], c='lime', s=25)
        ax.scatter(xv[-1, 0], xv[-1, 1], c='red', s=25)

    ax.set_title('Rosenbrock Contour with Multiple Trajectories')
    ax.set_xlabel('$x_1$'); ax.set_ylabel('$x_2$')
    plt.colorbar(CS, ax=ax, shrink=0.8)
    ax.legend()
    plt.tight_layout()
    plt.show()


def armijo_descent(x,d,f_val,g,c,b):
    a=1.0
    while True:
        xk=x+a*d
        fk=fun(xk)
        if fk<=f_val + c*a*float(g.T@d):
            return a
        a*=b


def run_method(x0,method,tolG=1e-8,maxIter=10000,b=0.75,c=0.001):
    x=x0.copy()
    f_val=fun(x)
    g=gfun(x)
    Hk=np.eye(2)
    traj=[x.copy()]
    count=0
    g_prev=None
    d_prev=None
    while count<maxIter:
        if np.linalg.norm(g)<tolG:
            break
        if method=="steepest":
            d=-g/np.linalg.norm(g)
            a=armijo_descent(x,d,f_val,g,c,b)
            x_new=x+a*d
            f_val=fun(x_new)
            g_new=gfun(x_new)
        elif method=="conjugate":
            d=-g if (count==0 or g_prev is None or d_prev is None) else (-g + float((g.T@g)/(g_prev.T@g_prev))*d_prev)
            a=armijo_descent(x,d,f_val,g,c,b)
            x_new=x+a*d
            f_val=fun(x_new)
            g_new=gfun(x_new)
        elif method=="newton":
            H=hfun(x)
            d=-np.linalg.solve(H,g)
            a=armijo_descent(x,d,f_val,g,c,b)
            x_new=x+a*d
            f_val=fun(x_new)
            g_new=gfun(x_new)
        elif method=="bfgs":
            d=-Hk@g
            a=armijo_descent(x,d,f_val,g,c,b)
            x_new,f_val,g_new,Hk=d_BFGS(x,g,Hk,a)
        else:
            raise ValueError("Unknown method")
        g_prev=g; d_prev=d; g=g_new; x=x_new
        traj.append(x.copy()); count+=1
    traj=np.hstack(traj).T
    print(f"{method.upper()} → iter:{count}, x_opt:{x.T}")
    plot_rosenbrock_with_trajectories(traj,f"{method.upper()} (Armijo)")



if __name__=="__main__":
    x0=np.array([[-2.0],[1.0]])
    for m in ["steepest","conjugate","newton","bfgs"]:
        run_method(x0,m)

# def fun(x):
#     x1= x[0][0]
#     x2= x[1][0]
#     f= (2*(x2-x1**2)**2) + ((1-x1)**2)
#     # print ('f is', f)
#     return f
 
# def gfun(x):
#     x1= x[0][0]
#     x2= x[1][0]
#     g11 = -8*x1*(x2 - x1**2) + 2*(x1 - 1)
#     g21 = 4*(x2 - x1**2)
#     return np.array([[g11,g21]]).T

# def hfun(x):
#     x1= x[0]
#     x2= x[1]
#     h= np.array([[-4*2*(x2+x1**2) , -4*2*x1],[-4*2*x1 , 2*2]])
#     return h

 
# def plot3DRosenbroke():

#     x1 = np.linspace(-4, 4, 161)
#     x2 = np.linspace(-5, 20, 501)
#     X, Y = np.meshgrid(x1, x2)

#     # Compute Z = f(x1,x2)
#     Z = np.zeros_like(X)
#     for i in range(X.shape[0]):
#         for j in range(X.shape[1]):
#             Z[i,j] = fun([[X[i,j]], [Y[i,j]]])

    
#     fig = plt.figure(figsize=(8, 6))
#     ax = fig.add_subplot(111, projection='3d')
#     ax.plot_surface(X, Y, Z, cmap='viridis', linewidth=0, alpha=0.8)
#     ax.set_title('3D Rosenbrock Function')
#     ax.set_xlabel('x1')
#     ax.set_ylabel('x2')
#     ax.set_zlabel('f(x1, x2)')

#     # --- 2D Contour Plot ---
#     fig, ax = plt.subplots(figsize=(7, 6))
#     CS = ax.contourf(X, Y, Z, levels=100, locator=ticker.LogLocator(), cmap=cm.PuBu_r)
#     ax.contour(X, Y, Z, colors='black', linewidths=0.5, alpha=0.5)
#     ax.set_title('Rosenbrock Contour Plot')
#     ax.set_xlabel('x1')
#     ax.set_ylabel('x2')

#     # Add colorbar and labels
#     plt.colorbar(CS, ax=ax, shrink=0.8)
#     plt.show()


# def plot_rosenbrock_with_trajectory(xval, name ):
#     x1 = np.linspace(-4, 4, 161)
#     x2 = np.linspace(-5, 20, 501)
#     X, Y = np.meshgrid(x1, x2)

#     # Compute Z = f(x1,x2)
#     Z = np.zeros_like(X)
#     for i in range(X.shape[0]):
#         for j in range(X.shape[1]):
#             Z[i,j] = fun([[X[i,j]], [Y[i,j]]])


#     # Prepare figure
#     fig, ax = plt.subplots(figsize=(7, 6))
#     CS = ax.contourf(X, Y, Z, levels=100, locator=ticker.LogLocator(), cmap=cm.PuBu_r)
#     ax.contour(X, Y, Z, colors='black', linewidths=0.4, alpha=0.5)

#     # Convert xval to np.array
#     xval = np.asarray(xval).reshape(-1, 2)

#     # Plot trajectory
#     ax.plot(xval[:, 0], xval[:, 1], 'r.-', markersize=2, linewidth=1.2, label=name)
#     ax.scatter(xval[0, 0], xval[0, 1], c='lime', s=30, label='Start')
#     ax.scatter(xval[-1, 0], xval[-1, 1], c='red', s=30, label='End')

#     # Labels & legend
#     ax.set_title('Rosenbrock Contour with Optimization Path')
#     ax.set_xlabel('$x_1$')
#     ax.set_ylabel('$x_2$')
#     plt.colorbar(CS, ax=ax, shrink=0.8)
#     ax.legend()
#     plt.tight_layout()
#     plt.show()



# if __name__ == '__main__':
#     plot3DRosenbroke()
    
    # print(fun(1,1))
    # x1=np.linspace(start=-4,stop=4, num=161)
    # x2=np.linspace(start=-5,stop=20,num=501)
    # print('x1:',x1)
    # print('x2:',x2)
    # # print(fun(x1, x2),gfun(x1,x2), hfun(x1,x2))
    # F=np.zeros(shape=(501,161))
    # for i in range(501):
    #     for j in range(161):
    #         F[i][j]=fun(x1[j],x2[i])
 
     
    # X=np.zeros(shape=(501,161)) 
    # for i in range(X.shape[0]):
    #     X[i,:]=x1
    # # print (X)    
        
      
    # Y=np.zeros(shape=(501,161)) 
    # for i in range(Y.shape[1]):
    #     Y[:,i]=x2   
   
    
    # fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    # surf = ax.plot_surface(X, Y, F, cmap=cm.coolwarm,
    #                    linewidth=0, antialiased=False) 
    # # plt.show()
    
   
    
    # fig, ax = plt.subplots()
    # CS = ax.contour(X, Y, F, levels= 100)
    # CS = ax.contourf(X, Y, F, locator=ticker.LogLocator(), cmap=cm.PuBu_r)
    # ax.clabel(CS, fontsize=10)
    # ax.set_title('Simplest default with labels')

    # ax.set_title('Contour Plot')
    # ax.set_xlabel('x1')
    # ax.set_ylabel('x2')

    # plt.show()
    
    
    #        # F[i][j]=1+np.log(F[i][j])
    #         # print(fi)
    # # F=1+np.log10(F)        
    # # fi=fun(x1,x2)
    # # print(fi)
    # # F=np.array(F) 
    # # print('shape',F.shape)       
    # # X, Y = np.meshgrid(x1,x2)  
    # # F=fun(X,Y)
    # # print(x1.shape) 
    # # print(x2.shape) 
    # # print(X.shape)
    # # print(Y.shape)
    # # Plot the surface.
    
    # # fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    # # surf = ax.plot_surface(x1, x2, F, cmap=cm.coolwarm,
    # #                    linewidth=0, antialiased=False) 
    # # plt.show()      
    # # fig, ax = plt.subplots(1, 1)
    # # # plots filled contour plot
    # # ax.contourf(X, Y, F, levels=100)