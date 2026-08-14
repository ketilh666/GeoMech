# -*- coding: utf-8 -*-
"""
Created on Mon Jun 22 13:50:19 2026

@author: KEHOK
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os

from geomech.press import press_1d
from geomech.normal import fault_stress
from geomech.normal import mohr_circles
from geomech.normal import mc_failure

#--------------------------
# Folders
#--------------------------

block = False
png = 'png_Demo/'
if not os.path.isdir(png): os.mkdir(png)

#-----------------------------------------------
# Job parameters
#-----------------------------------------------

# Scaling (m, s) -> (km, days)
xscl, xunt = 1/1000, 'km'
tscl, tunt = 1/(24*60*60), 'days'
dscl, dunt = xscl**2/tscl, 'km2/day'

# Principal stresses [MPa]
sig_v = 61.0     # sig_1 = vertical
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
c0 = 2.5        # Fault cohesion
mu = 0.6        # Fault feriction coefficient

# Pars for pressure diffusion
D = dscl*100 # 100 m2/s 
Pi, Ps = 25, 40 # [MPa]
P_ref, T_ref = Pi, 140.0 # P (hydrostat) and T with no injection

# x_flt, krun =  100, 0 # x_fault in meters
x_flt, krun = 5000, 0 # x_fault in meters

#--------------------------------------------
# 1D pressure diffusion in porous rock
#--------------------------------------------

xarr = xscl*np.linspace(0, x_flt, 2)          # 10000m = 10km
tarr = tscl*np.linspace(24*60*60, 60*24*60*60, 60)  # 5184000s = 60 days
P1  = press_1d(xarr, tarr, Pi, Ps, D)
P2  = press_1d(xarr, tarr, P1[:,-1], Pi, D)

P = np.concat((P1,P2), axis=1)
t = np.concat((tarr, tarr[-1]+tarr))
    
#-----------------------------
# Run pars
#-----------------------------

# Fault parameters
dip    = 60.0           # Fault dip angle from horizontal (0-90)
delta_P_max =  5.0      # Injection pressure head
nth, nhl = len(t)//2, 1 # timesteps to plot Mohr circles
kk0, kk1 = 0, 1            # Distance from injection
if krun == 0:
    strike = sig_H_azim        # Strøkretning målt med klokken fra Nord (0-360)
    delta_T_min = 0.
elif krun == 1:
    strike = sig_H_azim + 45   # Strøkretning målt med klokken fra Nord (0-360)
    delta_T_min = 0.
elif krun == 2:
    strike = sig_H_azim + 90   # Strøkretning målt med klokken fra Nord (0-360)
    delta_T_min = 0.
elif krun == 3:
    strike = sig_H_azim + 45   # Strøkretning målt med klokken fra Nord (0-360)
    delta_T_min = -5.

# Time stpes to store Mohr circles
jt_mc_list = [0, nhl, nth-nhl, nth+nhl]

#-----------------------------------
# Loop over time 
#-----------------------------------

# Lists capturing every time step
ten_d_list, ten_s_list, cfs_list = [], [], []

# Lists capturing mohr circles
mc_list, flt_list, t_mc_list = [], [], []

# Precompute some pressure stuff
delta_P = P[kk0,:] -Pi
delta_T = np.zeros_like(delta_P)

nt = t.shape[0]
for it in range(nt):
        
    flt = fault_stress(sig_v, sig_H, sig_h, sig_H_azim,
                       P[kk1, it], delta_P[it], delta_T[it], 
                       E, nu, beta, alfa, strike, dip)
    
    # Store dilation/slip tendency and CFS
    ten_d_list.append(flt['ten_d'])
    ten_s_list.append(flt['ten_s'])
    cfs_list.append(flt['tau'] - (c0 + mu*flt['sig_ne']))

    if it in jt_mc_list:

        print(f'it, Pj, delta_Pj = {it}, {P[kk1,it]:.1f}, {delta_P[it]:.1f}')
        # Compute the Mohr circles
        mc = mohr_circles(flt['sig_1e'], flt['sig_2e'], flt['sig_3e'])

        # Store Mohr-circle and fault state for plotting
        t_mc_list.append(t[it])
        mc_list.append(mc)
        flt_list.append(flt)
        
# Make arrays
cfs_arr = np.array(cfs_list)
ten_d_arr = np.array(ten_d_list)
ten_s_arr = np.array(ten_s_list)

#-------------------------------
# Mohr and fault-state plot
#-------------------------------        
        
labs = [f't={t[jt]:.0f}' for jt in jt_mc_list]
kols = ['green', 'dodgerblue', 'tomato', 'darkviolet']

figa, ax = plt.subplots(figsize=(10, 6))
# Failure line
sig_mc, tau_mc = mc_failure(c0, mu, [0, (2/3)*sig_v])
ax.plot(sig_mc, tau_mc, '-', c='darkred', lw=3, label='Failure line')

for ii, (jt, mc, flt) in enumerate(zip(jt_mc_list, mc_list, flt_list)):
    
    lab = labs[ii]
    kol = kols[ii]

    print(ii,jt, lab)
                
    ax.plot(mc['s13'], mc['t13'], color=kol, 
            linestyle='-', linewidth=2.5, label=f'Mohr: {lab}')
    ax.plot(mc['s12'], mc['t12'], color=kol, 
            linestyle=':', linewidth=1.5)
    ax.plot(mc['s23'], mc['t23'], color=kol, 
            linestyle='--', linewidth=1.5)
        
    # Plot fault effective normal stress and shear stress
    ax.plot(flt['sig_ne'], flt['tau'], 'o', color=kol, markersize=10, 
            markeredgecolor='k', zorder=5, label=f'Fault: {lab}')
        
# PLot labeling
ax.set_xlabel('Effective normal stress ($\\sigma^\prime_n$) [MPa]', fontsize=12)
ax.set_ylabel('Shear stress ($\\tau $) [MPa]', fontsize=12)
ax.set_title(f'Mohr-Coulomb analysis with injection: flt_dist={xscl*x_flt}km\n'
             f'Noraml-fault strike={strike}°, dip={dip}°, $\sigma_{{H}}$-azimuth={sig_H_azim}°')
ax.grid(True, linestyle=':', alpha=0.6)
ax.legend(loc='upper left', ncol=1, fontsize=10)
ax.axis('scaled')
ax.set_xlim(0, 40)
ax.set_ylim(0, 25)

figa.tight_layout(pad=1.)
figa.savefig(png + f'Mohr_{x_flt:.0f}_{krun}.png')
            
#----------------------------------------------
# Dilation/slip tendency and CFS
#----------------------------------------------

# PLot slip and dilation tendency (numers between 0 and 1)
figb, bxs = plt.subplots(2,1, figsize=(8, 7))

bx = bxs.ravel()[0]
bx.plot(t, ten_d_arr, 'o-', label='dilation tendency')
bx.plot(t, ten_s_arr, 'd-', label='slip tendency')
bx.set_ylim(0, 1.25)
bx.legend()
bx.set_ylabel('Dilation and slip tendency [-]')
bx.set_title('Dilation and slip tendency')

bx = bxs.ravel()[1]
bx.plot(t, cfs_list, 'k-')
bx.fill_between(t[cfs_arr>=0], cfs_arr[cfs_arr>=0], 0, color='red')
bx.hlines(0, t[0], t[-1], colors='k', linestyles='dashed')
bx.set_ylim(-6, 3)
bx.set_ylabel('CFS [MPa]')
bx.set_title('Coulomb failure stress')

for bx in bxs.ravel():
    bx.set_xlim(t[0], t[-1])
    bx.set_xlabel(f'time [{tunt}]')

figb.suptitle(f'CFS: '
              f'Fault strike={strike}°, dip={dip}°, $\sigma_{{H}}$-azimuth={sig_H_azim}°, '
              f'flt_dist={xscl*x_flt}km')
figb.tight_layout(pad=1.)
figb.savefig(png + f'CFS_slip_and_Dilation_{x_flt:.0f}_{krun}.png')
    
#----------------------------------------
# PLots
#----------------------------------------
    
fig, ax = plt.subplots(1, figsize=(10,6))
ax.plot(t, P[kk0, :], 'o-', label=f'Injection pressure at x={xarr[kk0]:.1f}{xunt}')
ax.plot(t, P[kk1, :], 'o-', label=f'Pore Pressure at  x={xarr[kk1]:.1f}{xunt}')
ax.set_xlabel(f'time [{tunt}]')
ax.set_ylabel('Pressure [MPa]')

twrk = [t[jt] for jt in jt_mc_list]
pwrk = [P[kk1, jt] for jt in jt_mc_list]
for ii, jt in enumerate(jt_mc_list):
    ax.scatter(twrk[ii], pwrk[ii], marker='o', s=128, edgecolor='k', 
               color=kols[ii], zorder=5, label=f'Fault: t={t[jt]:.1f}')

ax.legend(loc='upper right')
ax.set_title(f'Pressure history: flt_dist={xscl*x_flt}km')
ax.set_xlim(-1, t[-1]+1)
ax.set_ylim(0.99*Pi, 1.01*Ps)

fig.tight_layout(pad=1.0)
fig.savefig(png + f'Pressure_Hist_{x_flt:.0f}.png')

plt.show(block=block)
