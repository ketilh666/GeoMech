# -*- coding: utf-8 -*-
"""
Created on Mon Jul 13 10:33:06 2026

@author: KEHOK
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os

from scipy.special import erf, erfc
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
    
    OBSOLETE: This is the old version. 
    The new version based on heaviside functions works better 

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

#--------------------------------------------------
# Analytical solution to 1D pressure diffusion
# Multiple signed pressure steps
# Using superposition of Heaviside step responses
#--------------------------------------------------

def press_1d_steps(x, t, Pi, dP, ts, D=1, method='erf'):
    """Analytical solution to 1D pressure diffusion with pressure steps.

    The pressure changes dP occur at times ts.
    Positive dP: pressure increase
    Negative dP: pressure decrease

    The diffusivity is given by
        D = k/(phi*mu*c)

    Parameters
    ----------
    x, t: array of float. Space and time coordinates
    Pi: float. Initial pressure
    dP: array of float. Signed pressure changes
    ts: array of float. Times of pressure changes
    D: float. Diffusivity
    method: str. 'erf' (accurate) or 'tanh' (approximate)

    Returns
    -------
    P: array of float, shape=(nx,nt). Pressure

    Programmed: KetilH and Copilot, 17. December 2026
    """

    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    dP = np.atleast_1d(np.asarray(dP, dtype=float))
    ts = np.atleast_1d(np.asarray(ts, dtype=float))

    if len(dP) != len(ts):
        raise ValueError('dP and ts must have the same length')
    if D <= 0:
        raise ValueError('D must be positive')
    if np.any(x < 0):
        raise ValueError('x must be non-negative')
    if method.lower() not in ('erf', 'tanh'):
        raise ValueError("method must be 'erf' or 'tanh'")

    nx, nt = x.shape[0], t.shape[0]
    P = Pi*np.ones([nt, nx], dtype=float)
    gx, gt = np.meshgrid(x, t)

    # Loop over pressure steps
    for jj in range(len(dP)):

        dt = gt - ts[jj]
        ind = dt > 0

        # Analytical diffusion response
        arg = np.zeros_like(dt)
        arg[ind] = 0.5*gx[ind]/np.sqrt(D*dt[ind])

        if method.lower() == 'tanh':
            P[ind] += dP[jj]*(1-tanh(arg[ind]))
        else:
            P[ind] += dP[jj]*(1-erf(arg[ind]))

        # Apply pressure step at the boundary
        ind0 = (dt == 0) & (gx == 0)
        P[ind0] += dP[jj]

    # Transpose on output for best index order
    return P.T

#===============================================
# Test script
#===============================================

if __name__ == '__main__':
    # Compare original two-stage solution with step superposition
 
    block = True
    png = 'png_MickeyMouse/'
    if not os.path.isdir(png): os.mkdir(png)

    #--------------------------------------------------
    # Space, time and pressure parameters
    #--------------------------------------------------
    xscl, xunt = 1/1000, 'km'
    tscl, tunt = 1/(24*60*60), 'days'
    dscl, dunt = xscl**2/tscl, 'km2/day'
    D = dscl*100.0               # 100 m2/s
    Pi = 25.0                    # MPa
    x = xscl*np.linspace(0, 10000, 101)
    t = np.linspace(0, 80, 801)  # days, includes all step times

    #--------------------------------------------------
    # Case 1: single injection step, followed by shut-in
    #--------------------------------------------------
    dP1 = np.array([5.0, -5.0])
    ts1 = np.array([0.0, 40.0])
    P1 = press_1d_steps(x, t, Pi, dP1, ts1, D)

    # Independent analytical reference (away from step times)
    Pref = np.full(P1.shape, Pi, dtype=float)
    for dp, tj in zip(dP1, ts1):
        active = t > tj
        Pref[:, active] += dp*erfc(x[:, None]/(2*np.sqrt(D*(t[active]-tj))[None, :]))
        at_step = np.isclose(t, tj, rtol=0, atol=1e-10)
        Pref[np.ix_(x == 0, at_step)] += dp
    err = np.max(np.abs(P1-Pref))
    print(f'Single-step analytical reference: max abs error = {err:.3e} MPa')
    assert err < 1e-10, 'Single-step analytical check failed'

    #--------------------------------------------------
    # Case 2: staircase injection and pressure reduction
    #--------------------------------------------------
    dP2 = np.array([1., 1., 1., 1., 1., -1., -1., -1., -1., -1.])
    ts2 = np.array([0, 2, 4, 6, 8, 40, 42, 44, 46, 48])
    P2 = press_1d_steps(x, t, Pi, dP2, ts2, D)

    # Wellhead pressure should follow cumulative signed increments
    for P, dp, ts, name in [(P1, dP1, ts1, 'single step'),
                            (P2, dP2, ts2, 'staircase')]:
        expected = Pi + np.sum(dp[:, None]*(t[None, :] >= ts[:, None]), axis=0)
        e = np.max(np.abs(P[0, :] - expected))
        print(f'{name}: max wellhead boundary error = {e:.3e} MPa')
        assert e < 1e-10, f'{name}: wellhead pressure check failed'

    #--------------------------------------------------
    # Pressure histories at selected distances
    #--------------------------------------------------

    labs = [f'Single step: $\Delta P$={dP1[0]:g} MPa', 
            f'Staircase $\Delta P_i$={dP2[0]:g} MPa']

    fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, P, title in zip(axs, [P1, P2], labs):
        for dist in [0., 0.1, 5.0]:
            ix = np.argmin(np.abs(x-dist))
            ax.plot(t, P[ix, :], label=f'x={x[ix]:g} {xunt}')
        ax.set_title(title)
        ax.set_xlabel(f'Time [{tunt}]')
        ax.grid(True, alpha=0.3)
        ax.legend()
    axs[0].set_ylabel('Pressure [MPa]')
    fig.suptitle('Pressure diffusion: single step versus staircase')
    fig.tight_layout()
    fig.savefig(png + 'Pressure_Plot2.png')

    fig, axs = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, dist in zip(axs, [0, 0.1, 5.0]):
        ix = np.argmin(np.abs(x-dist))
        for P, lab in zip([P1, P2], labs):
            ax.plot(t, P[ix, :], label=f'{lab}')
        ax.set_title(f'Distance {dist:.1f} {xunt}')
        ax.set_xlabel(f'Time [{tunt}]')
        ax.grid(True, alpha=0.3)
        ax.legend()
    axs[0].set_ylabel('Pressure [MPa]')
    fig.suptitle('Pressure diffusion: single step versus staircase')
    fig.tight_layout()
    fig.savefig(png + 'Pressure_PLot3.png')
    

    plt.show(block=block)

