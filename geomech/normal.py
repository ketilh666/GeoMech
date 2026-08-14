# -*- coding: utf-8 -*-
"""
Created on Mon Jun 15 15:57:13 2026

@author: KEHOK
"""

#------------------------------------------------------------
# Functions for rock mechanical analysis and fault stability
# Programmed by KetilH and Gemini 16. June 2026
# For normal faults (strike slip and reverse will come later)
#------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os

from scipy.special import erf
from numpy import tanh

from geomech.press import press_1d

#-----------------------------------------
#  Mohr-Couilomb failure criterion
#-----------------------------------------

def mc_failure(c0, mu, sigs):
    """ Mohr-coulomb failure criteron."""
    sigc = np.array(sigs)
    tauc = c0 + mu*sigc
    return sigc, tauc

#-------------------------------------------------------------
# Mohr circles
#-------------------------------------------------------------

def mohr_circles(sig_1e, sig_2e, sig_3e):
    """Compute the 3 Mohr circles, for plotting 
    
    Parameters
    ----------
    s1_e, s2_e, s3_e: float. Principal effective stresses 
    
    Principal stresses are ordered in the standard way:
        sig_1e > sig_2e > sig_3e
    
    Returns
    -------
    mc: dict. (sn, tau) coords for 3 Mohr circles
    
    Programmed: KEtilH, 22. June 2026
    """
    
    theta = np.linspace(0, np.pi, 181)
    
    # Mohr Circle 1-3 (largest)
    r13 = (sig_1e - sig_3e) / 2.0
    c13 = (sig_1e + sig_3e) / 2.0
    s13 = c13 + r13*np.cos(theta)
    t13 = np.abs(r13*np.sin(theta))
    
    # Mohr CircleCircle 1-2
    r12 = (sig_1e - sig_2e) / 2.0
    c12 = (sig_1e + sig_2e) / 2.0
    s12 = c12 + r12*np.cos(theta)
    t12 = np.abs(r12*np.sin(theta))
    
    # Mohr Circle 2-3 
    r23 = (sig_2e - sig_3e) / 2.0
    c23 = (sig_2e + sig_3e) / 2.0
    s23 = c23 + r23*np.cos(theta)
    t23 = np.abs(r23*np.sin(theta))
    
    mc = {
        's13': s13,
        't13': t13,
        's12': s12,
        't12': t12,
        's23': s23,
        't23': t23,
        'sig_1e': sig_1e,
        'sig_2e': sig_2e,
        'sig_3e': sig_3e
        }
        
    return mc


#-------------------------------------------------------------
# normal and shear stress on a normal fault
#-------------------------------------------------------------

def fault_stress(sig_v, sig_H, sig_h, sig_H_azim, P, delta_P, delta_T, 
                 young, poisson, beta, alfa, strike, dip,  **kwargs):
    
    """Compute effective stresses with effects of pressure and temperature strains,
    and project stresses onto the fault plane to get normal and shear stresses.
    
    This function is for normal faults, where principal stresses are
        (sig_1, sig_2, sig_3) = (sig_v, sig_H, sig_h)
        
    Note: P and delta_P do not refer to the same location
        P is the pore pressure at the fault
        delta_P is the elevated injection pressure (rel hydrostatic) in the well.
       
    Parameters
    ----------
    sig_v, sig_H, sig_h: float. Principal stresses [MPa]
    P: float. Pore pressure at the fault [MPa]
    delta_P: float. Injection overpressure [MPa] (P_inj = P0 + delta_P)
    delta_T: float. Injection temperature change [K] (T_inj = T0 0+ delta_T)
    young, poisson. float. Youngs modulus [GPa] and Poisson ratio [-]
    beta: Biot coefficient (default is beta=0.6)
    alfa: Thermal expansion coefficient (default is alfa=1e-5)
    strike: float. Fault strike (north=0, east=90, south=180, west=270)
    dip: float. Fault dip (horizontal=0, vertical=90)
    sig_H_azim: float. Azimuth of max horizontal stress (north=0, east=90, etc)
    
    kwargs
    ------
       
    Returns   
    -------
    ig_1e, sig_2e, sig_3e: float. Principal effective stresses
    sig_ne: float. Effective normal stress on the fault
    tau. Shear stress on the fault
    
    Programmed: KetilH, 16.June 2026   
    """
    
    # Coefficients controlling strain due to pressure and tmeprature
    beta = kwargs.get('beta', 0.6)  
    alfa = kwargs.get('alfa', 1e-5)
    
    # Poro and thermo elastic effects
    pm = beta * ((1.0 - 2.0 * poisson) / (1.0 - poisson))
    tm = alfa*young / (1.0 - poisson)
    delta_sig_h = delta_sig_H = (pm * delta_P) + (tm * delta_T)
    
    # Effective principal stresses with pressure and temperature effects. 
    # Using geology convention: Compression = Positive
    sig_1e = sig_v - P
    sig_2e = sig_H + delta_sig_H - P
    sig_3e = sig_h + delta_sig_h - P
    
    # Degrees to radians
    d2r = np.pi/180.
    dip_rad = d2r*dip    
    # Angle between fault strike and max horizontal stress azimuth
    psi = d2r*(strike - sig_H_azim)
    
    # Fault plane normal in principal stress axex (1=Vertikal, 2=SHmax, 3=Shmin)
    # 3D rotation for strike and dip rel principal stress axes
    n1 =  np.cos(dip_rad)                  # Vertical comp
    n2 =  np.sin(dip_rad) * np.sin(psi)    # Component along sig_H
    n3 = -np.sin(dip_rad) * np.cos(psi)    # Component along sig_h
    n = np.array((n1, n2, n3))
    
    # # Define stress tensor in principal stress space
    # # 1 = vertical, 2 = max horizontal, 3 = min horizontal
    # sig_princ_eff = np.array([
    #     [sig_1e, 0.0,    0.0],
    #     [0.0,    sig_2e, 0.0],
    #     [0.0,    0.0,    sig_3e]
    # ])     
    # # Traction on the fault plane: Matrix-vector version
    # traction = sig_princ_eff @ n

    # Traction on the fault plane: Faster version
    sig_princ_eff = np.array((sig_1e, sig_2e, sig_3e))
    traction = sig_princ_eff*n
    
    # Effective normal stress on the fault plane
    sig_ne = np.dot(traction, n)
    
    # Shear stress on the fault plane
    traction_sq = np.dot(traction, traction)
    tau = np.sqrt(np.maximum(0.0, traction_sq - sig_ne**2))
    
    # Slip and dilation tendency
    sw1 = np.max([sig_1e, sig_2e, sig_3e])
    sw3 = np.min([sig_1e, sig_2e, sig_3e])
    ten_d = (sw1 - sig_ne)/(sw1 - sw3)
    ten_s = np.abs(tau/sig_ne)
    
    # Return dict
    flt_data = {
        'sig_ne': sig_ne, # Normal stress  
        'tau'   : tau,    # Tangential stress
        'ten_d' : ten_d,  # Normal stress  
        'ten_s' : ten_s,  # Tangential stress
        'sig_1e': sig_1e, # Largest principal stress
        'sig_2e': sig_2e, # Middle principal stress
        'sig_3e': sig_3e, # Minimum principal stress
        }
    
    # return sig_ne, tau, ten_d, ten_s, [sig_1e, sig_2e, sig_3e]
    return flt_data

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
    # Seismicity
    #----------------------------------------
    
    # Principal stresses [MPa]
    sig_v = 61.0     # sig_1 = vertical
    # sig_H = 54.0     # sig_2 = max horizontal
    sig_H = 59.0     # sig_2 = max horizontal
    sig_h = 36.0     # sig_3 = min horizontal
    
    # Azimuth of the sig_H direction (north=0, east=90, etc) [degrees]
    sig_H_azim = 30.0     
    
    # Rock properties
    nu = 0.15       # Poisson ratio
    E  = 20000.0    # Youngs modulus [MPa]
    beta = 1.0      # Biot coefficient
    alfa = 1e-5     # Thermal expansion coefficient
    
    # Mohr-Coulomb failure line
    c0 = 1.5        # Fault cohesion
    # c0 = 3.0        # Fault cohesion
    mu = 0.6        # Fault feriction coefficient
    
    krun = 0
    # Fault parameters
    dip    = 60.0       # Fallvinkel målt fra horisontalen (0-90)
    delta_P_max =  5.0
    if krun == 0:
        strike = sig_H_azim    # Strøkretning målt med klokken fra Nord (0-360)
        delta_T_min = 0.
    elif krun == 1:
        strike = sig_H_azim + 45   # Strøkretning målt med klokken fra Nord (0-360)
        delta_T_min = 0.
    elif krun == 2:
        strike = sig_H_azim + 90   # Strøkretning målt med klokken fra Nord (0-360)
        delta_T_min = 0.
    elif krun == 3:
        strike = sig_H_azim + 45 # Strøkretning målt med klokken fra Nord (0-360)
        delta_T_min = -5.
    
    # Points on the pore pressure history
    jj_list = [0, 2, 140, 146]
    sig_fault = []
    tau_fault = []
    
    kk0, kk1 = 0, 5
    Pj = [P[kk1, jj] for jj in jj_list]
    delta_Pj = [P[kk0, jj] -Pi for jj in jj_list]   
    delta_Tj = [0, delta_T_min, delta_T_min, 0]

    #-----------------------------------
    # PLots
    #-----------------------------------
    
    labs = [f't={t[jj]:.0f}' for jj in jj_list]
    kols = ['green', 'dodgerblue', 'tomato', 'darkviolet']
    theta = np.linspace(0, np.pi, 181)

    fig, ax = plt.subplots(1, figsize=(10,6))
    ax.plot(t, P[kk0, :], 'o-', label=f'Injection pressure at x={x[kk0]:.1f}{xunt}')
    ax.plot(t, P[kk1, :], 'o-', label=f'Pore Pressure at  x={x[kk1]:.1f}{xunt}')
    ax.set_xlabel(f'time [{tunt}]')
    ax.set_ylabel('Pressure [MPa]')
    
    twrk = [t[jj] for jj in jj_list]
    pwrk = [P[kk1, jj] for jj in jj_list]
    for ii, jj in enumerate(jj_list):
        ax.scatter(twrk[ii], pwrk[ii], marker='o', s=128, edgecolor='k', 
                   color=kols[ii], zorder=5, label=f'Fault: t={t[jj]:.1f}')
    
    ax.legend(loc='upper right')
    ax.set_title('Pressure history')
    ax.set_xlim(-2, 120)
    ax.set_ylim(24.8, 30.2)

    fig.tight_layout(pad=1.0)
    fig.savefig(png + 'Pressure_History.png')

    figa, ax = plt.subplots(figsize=(10, 6))
    # Failure line
    sig_mc, tau_mc = mc_failure(c0, mu, [0, 40])
    ax.plot(sig_mc, tau_mc, '-', c='darkred', lw=3, label='Failure line')

    ten_d_list, ten_s_list, t_list, cfs_list = [], [], [], []
    for ii, jj in enumerate(jj_list):
        
        lab = labs[ii]
        kol = kols[ii]
        
        print(f'ii, Pj, delta_Pj = {ii}, {Pj[ii]:.1f}, {delta_Pj[ii]:.1f}')
        flt = fault_stress(sig_v, sig_H, sig_h, sig_H_azim,
                           Pj[ii], delta_Pj[ii], delta_Tj[ii], E, nu,
                           beta, alfa, strike, dip)
    
        # Compute the Mohr circles
        mc = mohr_circles(flt['sig_1e'], flt['sig_2e'], flt['sig_3e'])
        
        # Store slip/dialtion tendency and CFS in lists for plotting
        t_list.append(t[jj])
        ten_d_list.append(flt['ten_d'])
        ten_s_list.append(flt['ten_s'])
        cfs_list.append(flt['tau'] - (c0 + mu*flt['sig_ne']))
        
        ax.plot(mc['s13'], mc['t13'], color=kol, 
                linestyle='-', linewidth=2.5, label=f'Mohr: {lab}')
        ax.plot(mc['s12'], mc['t12'], color=kol, 
                linestyle=':', linewidth=1.5)
        ax.plot(mc['s23'], mc['t23'], color=kol, 
                linestyle='--', linewidth=1.5)
        
        # Plot fault effective normal stress and shear stress
        ax.plot(flt['sig_ne'], flt['tau'], 'o', color=kol, markersize=10, 
                markeredgecolor='k', zorder=5, label=f'Fault: {lab}')
        
        # Print report to stdout
        sn_e, tau = flt['sig_ne'], flt['tau']
        cfs = flt['tau'] - (c0 + mu*flt['sig_ne'])
        s1_e, s2_e, s3_e = flt['sig_1e'], flt['sig_2e'], flt['sig_3e']
        print(f'=== krun={krun}: t={t[jj]:.0f}{tunt} ===')
        print(f'  Reservoar: P={Pj[ii]:.2f} MPa ')
        print(f'  Effectiv principal stress: sj_e=({s1_e:.2f}, {s2_e:.2f}, {s3_e:.2f}) MPa ')
        print(f'  Fault: effective normal stress: sn`={sn_e:.2f} MPa, tau={tau:.2f} MPa')
        print(f'  Coulomb Failure Stress (CFS): {tau - (c0 + mu*sn_e):.2f} MPa -> {"FAILURE !!!" if cfs>=0 else "STABLE"}\n')
        
    # PLot labeling
    ax.set_xlabel('Effective normal stress ($\\sigma^\prime_n$) [MPa]', fontsize=12)
    ax.set_ylabel('Shear stress ($\\tau $) [MPa]', fontsize=12)
    ax.set_title(f'Mohr-Coulomb analysis with injection\n'
                 f'Noraml-fault strike={strike}°, dip={dip}°, $\sigma_{{H}}$-azimuth={sig_H_azim}°')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper left', ncol=1, fontsize=10)
    ax.axis('scaled')
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 25)
    
    figa.tight_layout(pad=1.)
    figa.savefig(png + f'Mickey_Mouse_Example_{krun}.png')
            
    # PLot slip and dilation tendency (numers between 0 and 1)
    stab_list = ["FAILURE" if cfs>=0 else "STABLE" for cfs in cfs_list]
    figb, bx = plt.subplots(figsize=(8, 5))
    bx.plot(t_list, ten_d_list, 'o-', label='dilation tendency')
    bx.plot(t_list, ten_s_list, 'd-', label='slip tendency')
    
    for tj, ten_s, cfs, stab in zip(t_list, ten_s_list, cfs_list, stab_list):
        txt = f'cfs={cfs:.1f} ({stab.lower()})'
        bx.text(tj, ten_s, txt)
        
    bx.legend()
    bx.set_ylim(0, 1)
    bx.set_xlabel(f'time [{tunt}]')
    bx.set_ylabel('Dilation and slip tendency [-]')
    bx.set_title('Dilation and slip tendency')
    figb.tight_layout(pad=1.)
    figb.savefig(png + f'Slip_and_Dilation_Tendency_{krun}.png')
        
    plt.show(block=block)

