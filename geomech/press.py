# -*- coding: utf-8 -*-
"""
Created on Mon Jul 13 10:33:06 2026

@author: KEHOK
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os

from scipy.special import erf
from numpy import tanh

#--------------------------------------------------
# Approximate solution to 1D pressure diffsion
# Using tanh as approximation to erf
#--------------------------------------------------

def press_1d(x, t, Pi, Ps, D=1, method='erf'):
    """Analytical solutin to 1D pressure diffusion using tanh 
    
    Injection:  Ps>Pi
    Production: Ps<Pi
        
    THe diffusivity is given by
        D = k/(phi*mu*c)
    where
        k = permeability
        phi = porosity
        mu = viscocity
        c = total (bulk) compressibility
        
    Alternatively
        D = kappa/S
    where
        kappa = k*rho*g/mu = hydraulic conductivity
        S = rho*g/(a+b*phi)specific storage

    Parameters
    ----------
    x, t: array of float. Space and time coordinates
    Pi: float. Initial pressure
    Ps: float. Constant (injection/production) pressure at x=0
    D: float. Diffusivity
    method: str. Which sigmoid? tanh (approx) or erf (accurate) solution

    Returns
    -------
    P:array of float, shape=(nt,nx). Pressure
    
    Example: modeling injection followed by shut in
        P1  = press_1d(x, t, Pi, Ps, D)
        P2  = press_1d(x, t, P1[-1,:], Pi, D)
    
    Programmed: KetilH, 17. June 2026    
    """

    nx, nt = x.shape[0], t.shape[0]
    P = np.zeros([nt, nx], dtype=float)
    gx, gt = np.meshgrid(x, t)
    # print(np.max(gx), np.max(gt))
    
    P[0,:] = Pi
    if method.lower()[0] == 't':
        # from numpy import tanh
        for it in range(1,nt):
            arg = 0.5*gx[it,:]/np.sqrt(D*gt[it,:])
            P[it,:] = Pi + (Ps-Pi)*(1-tanh(arg))
        
    else:
        # from scipy.special import erf
        for it in range(1,nt):
            arg = 0.5*gx[it,:]/np.sqrt(D*gt[it,:])
            P[it,:] = Pi + (Ps-Pi)*(1-erf(arg))
            
    # Transpos on output for best index order
    return P.T

#===============================================
# Test script
#===============================================

if __name__ == '__main__':
    
    block = False
    png = 'png_MickeyMouse/'
    if not os.path.isdir(png): os.mkdir(png)

    #--------------------------------------------
    # 1D pressure diffusion in porous rock
    #--------------------------------------------
    
    xscl, xunt = 1/1000, 'km'
    tscl, tunt = 1/(24*60*60), 'days'
    dscl, dunt = xscl**2/tscl, 'km2/day'
        
    # User pars
    D = dscl*100 # 100 m2/s 
    Pi, Ps = 25, 30 # [MPa]
    P_ref, T_ref = Pi, 140.0 # P (hydrostat) and T with no injection

    xarr = xscl*np.linspace(0, 10000, 11)          # 10000m = 10km
    tarr = tscl*np.linspace(1, 60*24*60*60, 144)  # 5184000s = 60 days
    P1  = press_1d(xarr, tarr, Pi, Ps, D)
    P2  = press_1d(xarr, tarr, P1[:,-1], Pi, D)
    
    P=np.concat((P1,P2), axis=1)
    t = np.concat((tarr, tarr[-1]+tarr))
    x = xarr
    
    
    #----------------------------------------
    # PLot pressure distribution
    #----------------------------------------
    
    kols = cm.tab10.colors
    fig = plt.figure(figsize=(8,5))
    jc = 0
    for ix in range(0, xarr.shape[0], 2):
        plt.plot(tarr, P1[ix,:], '-', c=kols[jc], label=f'x={xarr[ix]:.1f} {xunt}')
        plt.plot(tarr+1*tarr[-1], P2[ix,:], '-', c=kols[jc])
        jc += 1
    plt.xlabel(f'time [{tunt}]')
        
    plt.ylabel('Pore pressure [MPa]')
    plt.legend()
    plt.title(f'Injection and draw-down: Diffusivity D={D:.1f} {dunt}')
    fig.tight_layout(pad=1.)
    fig.savefig(png + 'Pressure_Diffusion.png')
    
    plt.show(block=block)

