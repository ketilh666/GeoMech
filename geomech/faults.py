# -*- coding: utf-8 -*-
"""
Created on Thu Jun 25 15:52:59 2026

@author: KEHOK
"""

#----------------------------------------------------------------
# Som functions to compute dip and strike of faults from Petrel
#----------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas as pd
import geopandas as gpd
import os
from scipy.ndimage import gaussian_filter1d
from matplotlib.tri import Triangulation
import matplotlib.colors as colors
import matplotlib.animation as animation

print('This is faults')

#-------------------------------------------
#  Clean up messy fault pickls from Petrel
#  Sort fault lines and picks
#-------------------------------------------

def clean_faults(gdf_list, **kwargs):
    """Clean up fault picks exported from Petrel:
        Sort fault lines (ascending)
        Sort picks in each line (ascending)
        
    Currently the faults must be in form of geopandas objects from shapefiles
        
    Parameters
    ----------
    gfd_list: List of faults (shape file obejcts)
    
    kwargs
    ------
    
    Returns
    -------
    flt_list: 
        list of faults, 
            list of picked lines and 
                dicts with (x,y,z) coordinates per line
                
    Programmed: KetilH, 25. June 2026
    """
    
    #-------------------------------------------------------------------
    # Get the fault coordinates and sort
    #   flt_list is a list of faults
    #   flt_list[jj] is a list of lines specifying each fault
    #   flt[jj][ii] is a dict with (x,y,z) coord of each fault line
    #       surface normals, dip and strike is added to the dict later
    #-------------------------------------------------------------------
    
    flt_list = []
    for gdf in gdf_list:
        
        wrk1 = gdf.geometry.get_coordinates(include_z=True)
        
        ind_unique = wrk1.index.unique()
        ww_list = []
        for idd in ind_unique:
            
            wrk2 = wrk1.loc[idd]
            xwrk = np.array(wrk2['x'])
            ywrk = np.array(wrk2['y'])
            zwrk = np.array(wrk2['z'])
            ind_sort = list(reversed(np.argsort(zwrk)))
        
            dd = {
                'x': xwrk[ind_sort],
                'y': ywrk[ind_sort],
                'z': zwrk[ind_sort]
                }
    
            ww_list.append(dd)
            
        # Sort fault line order
        yl_list = [ww_list[kk]['y'][0] for kk in range(len(ww_list))]
        jl_list = np.argsort(yl_list)
        
        ww2_list = []
        for ii, jl in enumerate(jl_list):
            ww2_list.append(ww_list[jl])
            
        flt_list.append(ww2_list)
        
    # return
    return flt_list

#------------------------------------
# Function computing strike and dip
#------------------------------------

def strike_and_dip(flt_list_in, **kwargs):
    """Compute surface normal, strike and dip of a fault from Petrel.
    
    The strike angle is defined on the range (-90,+90) degrees to get
    continuity at 0. THis is different from the normal convention.
    
    Parameters
    ----------
    flt_list_in. list of lists of dicts with keys=(x,y,z)
    
    Returns
    -------
    flt_list_out: list of lists. Same as input, with som new dict keys added.
                   keys=(x,y,z,a,b,c,d,dip,strike)
                   surf_norm = (a,b,c) for a plane ax+by+cz=d
    flt_list_mean: dict. Some mean properties of the fault plane
    
    Programmed KetilH, 26. June 2026
    """

    ss = kwargs.get('ss', 5) # varians for agussian filter

    nflt = len(flt_list_in)    
    r2d = 180/np.pi
    eps = 1e-6 # A small number t oavoid division by zero

    ####################################################################
    # Possible conventions for strike, dip and SHmax
    ####################################################################
    
    kh_test = False
    if kh_test:
        r2d = 180/np.pi
        snx_list = [-1,  1,  1, -1]
        sny_list = [ 1,  1, -1, -1]
        
        print('### Strike in the range (0, 360) deg')
        for jj, (snx, sny) in enumerate(zip(snx_list, sny_list)):
            
            # This gives the strike in (-180, +180) degrees
            phi = np.atan2(snx,sny)
            eta = np.atan2(-sny,snx)
            
            # This modifies strike to (0, 360) degrees
            # if eta < 0: eta = eta + 2*np.pi
            # if phi < 0: phi = phi + 2*np.pi
              
            print(f'jj, phi, strike = {jj}, {r2d*phi:6.0f}, {r2d*eta:6.0f}')
            
        print('### Strike in the range (0, 180) deg')
        for jj, (snx, sny) in enumerate(zip(snx_list, sny_list)):
        
            # This gives the strike in (-90, +90) degrees
            phi = np.atan(snx/sny)
            eta = np.atan(-sny/snx)
        
            # This gives the strike in (0, 180) degrees
            # if eta < 0: eta = eta + 1*np.pi
            # if phi < 0: phi = phi + 1*np.pi
        
            print(f'jj, phi, strike = {jj}, {r2d*phi:6.0f}, {r2d*eta:6.0f}')
    
    #-------------------------------------------------------------------
    # Get the fault coordinates and sort
    #   flt_list is a list of faults
    #   flt_list[jj] is a list of lines specifying each fault
    #   flt[jj][ii] is a dict with (x,y,z) coord of each fault line
    #       surface normals, dip and strike is added to the dict later
    #-------------------------------------------------------------------

    flt_list_mean = [None for jj in range(nflt)]
    flt_list_out  = [None for jj in range(nflt)]

    #--- Loop over faults
    for jj in range(nflt):
    
        # Init 
        flt_in = flt_list_in[jj]
        flt_out = [None for ff in flt_in]

        nl = len(flt_in)
        print(f'fault {jj}: nl={nl}')
        #--- Loop over picked lines in current fault
        for ii in range(nl-1):
            
            print(ii, nl)
    
            ww1 = flt_in[ii]    # Current
            ww2 = flt_in[ii+1]  # Next
            
            rv1 = np.vstack((ww1['x'], ww1['y'], ww1['z'])).T
            rv2 = np.vstack((ww2['x'], ww2['y'], ww2['z'])).T
            
            nz = ww1['z'].shape[0]
    
            # Avoid the looping above
            kz_list = []
            for iz in range(nz-1):
                kz_list.append(np.argmin(np.abs(rv1[iz,2]-rv2[:,2])))
    
            v1 = rv1[1:,:]-rv1[0:-1,:]
            v2 = rv2[kz_list,:]-rv1[0:-1,:]
            sn = np.cross(v1, v2)
            rm = 1/np.sqrt(np.sum(sn*sn, axis=1))
            sn[:,0] = sn[:,0]*rm
            sn[:,1] = sn[:,1]*rm
            sn[:,2] = sn[:,2]*rm
            ind = sn[:,2]<=0
            sn[ind, :] = -sn[ind, :] 
            
            sn = np.vstack((sn, sn[-1,:]))
    
            (ww1['a'], ww1['b'], ww1['c'])  = sn.T        
            ww1['d'] = ww1['a']*ww1['x'] + ww1['b']*ww1['y'] + ww1['c']*ww1['z']
            
            # strike and dip
            ww1['dip'] = r2d*(np.pi/2 - np.atan(sn[:,2]/(np.sqrt(sn[:,0]**2 + sn[:,1]**2)+eps)))
            ww1['strike'] = r2d*(np.atan( -(sn[:,1]*sn[:,0]) / (sn[:,0]**2+eps**2)))
            # strike = r2d*(np.atan(-sn[:,1]/sn[:,0]))
            # jnd = strike<0
            # strike[jnd] = strike[jnd] + 180.0
            # ww1['strike'] = strike
    
            flt_out[ii] = ww1.copy()
                        
        # Last element
        flt_out[nl-1] = {}
        
        for key in ['x', 'y', 'z']:
            flt_out[nl-1][key] = flt_in[nl-1][key]
                
        for key in ['a', 'b', 'b', 'd', 'dip', 'strike']:
            flt_out[nl-1][key] = flt_out[nl-2][key]
                
        # Some statistics for the current fault
        ktop = [np.argmax(flt_out[ii]['z']) for ii in range(nl)]
        dip_mean = np.array([np.nanmean(flt_out[ii]['dip']) for ii in range(nl)])
        strike_mean = np.array([np.nanmean(flt_out[ii]['strike']) for ii in range(nl)])
        flt_mean = {
            'x_tr': np.array([flt_out[ii]['x'][ktop[ii]] for ii in range(nl)]),
            'y_tr': np.array([flt_out[ii]['y'][ktop[ii]] for ii in range(nl)]),
            'z_tr': np.array([flt_out[ii]['z'][ktop[ii]] for ii in range(nl)]),
            'dip_tr': np.array([flt_out[ii]['dip'][ktop[ii]] for ii in range(nl)]),
            'strike_tr': np.array([flt_out[ii]['strike'][ktop[ii]] for ii in range(nl)]),
            'dip_mean': dip_mean,
            'strike_mean': strike_mean,
            'dip_sm': gaussian_filter1d(dip_mean, ss),
            'strike_sm': gaussian_filter1d(strike_mean, ss),
            'n_pick': np.array([flt_out[ii]['z'].shape[0] for ii in range(nl)])   
            }
    
        flt_list_out[jj] = flt_out.copy()
        flt_list_mean[jj] = flt_mean.copy()
    
    return flt_list_out, flt_list_mean

#-----------------------------------
# PLotting, only plotting
#-----------------------------------

def plot_faults(flt_list_out, flt_list_mean, **kwargs):
    """QC plot of faults, surface normals, dip, strike
    
    Parameters
    ----------
    flt_list_in. list of lists of dicts with keys=(x,y,z)
    
    kwargs
    ------
    scl: float. scl=1 for m and scl=1e-3 for km
    png: str. Directory for dumping png files
    
    Programmed KetilH, 26. June 2026
    """

    nflt_out = len(flt_list_out)

    scl = kwargs.get('scl', 1)
    pngfiles = kwargs.get('pngfiles', [f'flt_{j}.png' for j in range(nflt_out)])
    png = kwargs.get('png', 'png/')
    if not os.path.isdir(png): os.mkdir(png)

    if scl < 0.1:
        xunt = 'km'
    else:
        xunt = 'm'
        
    print(f'png = {png}')
    
    figs = []
    for jj in range(nflt_out):
        
        fig = plt.figure(figsize=(18, 10))
        ax1 = fig.add_subplot(231, projection='3d')
        ax2 = fig.add_subplot(232)
        ax3 = fig.add_subplot(233)
        ax4 = fig.add_subplot(234)
        ax5 = fig.add_subplot(235)
        ax6 = fig.add_subplot(236)
        
        # Set 
        ax_elev, ax_azim, ax_roll = 35,-115, 10
        ax1.view_init(ax_elev, ax_azim, ax_roll) 
    
        # Plotting the lines of the current fault
        flt_out = flt_list_out[jj]
        flt_mean = flt_list_mean[jj]
    
        # 3D fault surface plot
        # plot_fault_tri_surf(ax1, flt_out, 'z', scl=scl)

        nl = len(flt_out)
        for ii in range(nl-1):
            
            if ii == 0: 
                kol2 = 'orange'
                lab = pngfiles[jj].split('.')[0]
            else: 
                kol2 = 'dodgerblue'
                lab= ''
    
            www = flt_out[ii]
            ax1.plot3D(scl*www['x'], scl*www['y'], scl*www['z'], 'o-', c=kol2, label=lab)
            ax2.plot(scl*www['x'], scl*www['y'], '-', c=kol2, label=lab)
            sc2 = ax2.scatter(scl*www['x'], scl*www['y'], marker='o', 
                              c=www['strike'], vmin=0, vmax=360, zorder=5)
            ax3.plot(scl*www['x'], scl*www['z'], '-', c=kol2, label=lab)
            sc3 = ax3.scatter(scl*www['x'], scl*www['z'], marker='o', 
                              c=www['dip'], vmin=-90, vmax=90, zorder=5)
                
            # PLot the surface normal
            nz  = www['z'].shape[0]
            sns = 1000*np.array([www['a'], www['b'], www['c']]).T
            for iz in range(nz):
                x1, y1, z1 = www['x'][iz], www['y'][iz], www['z'][iz]
                ax1.plot(scl*np.array([x1, x1+sns[iz,0]]), 
                         scl*np.array([y1, y1+sns[iz,1]]), 
                         scl*np.array([z1, z1+sns[iz,2]]), 'r-')

        # Make circles circles
        ax1.axis('scaled')
        ax2.axis('scaled')
        ax3.axis('scaled')
    
        #--- Axis labeling
        ax1.set_xlabel(f'x [{xunt}]')
        ax1.set_ylabel(f'y [{xunt}]')
        ax1.set_zlabel(f'z [{xunt}]')
        
        ax2.set_xlabel(f'x [{xunt}]')
        ax2.set_ylabel(f'y [{xunt}]')
        
        ax3.set_xlabel(f'x [{xunt}]')
        ax3.set_ylabel(f'z [{xunt}]')
            
        # PLot some fault trace properties across fault lines
    
        ax2.plot(scl*flt_mean['x_tr'], scl*flt_mean['y_tr'], '-', c='green', zorder=6)
        sc2 = ax2.scatter(scl*flt_mean['x_tr'], scl*flt_mean['y_tr'], marker='o', s=128, 
                          vmin=0, vmax=360, c=flt_mean['strike_tr'], zorder=7)
        cb2 = ax2.figure.colorbar(sc2, ax=ax2, label='trace strike [deg]')
        
        ax3.plot(scl*flt_mean['x_tr'], flt_mean['z_tr'], '-', c='green', zorder=6)
        sc3 = ax3.scatter(scl*flt_mean['x_tr'], flt_mean['z_tr'], marker='o', s=128, 
                          vmin=0, vmax=90, c=flt_mean['dip_tr'], zorder=7)
        cb3 = ax3.figure.colorbar(sc3, ax=ax3, label='trace dip [deg]')
        
        lines = [il for il in range(len(flt_list_out[jj]))]
        ax4.plot(lines, flt_mean['n_pick'], 'o-', label='n_pick')
        ax4.set_ylabel('n_pick [-]')
       
        ax5.plot(lines, flt_mean['strike_tr'], 'o-', label='"trace" strike')
        ax5.plot(lines, flt_mean['strike_mean'], 'o-', label='mean strike')
        ax5.plot(lines, flt_mean['strike_sm'], 'o-', label=f'smooth mean')
        ax5.set_ylabel('Fault strike [deg]')
        
        ax6.plot(lines, flt_mean['dip_tr'], 'o-', label='"trace" dip')
        ax6.plot(lines, flt_mean['dip_mean'], 'o-', label='mean dip')
        ax6.plot(lines, flt_mean['dip_sm'], 'o-', label=f'smooth mean')
        ax6.set_ylabel('Fault dip [deg]')
        
        for ax in [ax4, ax5, ax6]:
            ax.set_xlabel('Fault line no [-]')
            ax.legend()
    
        ax1.set_title('Fault picks and surface normals')
        ax2.set_title('Fault picks xy-plane')
        ax3.set_title('Fault picks xz_plane')
        ax4.set_title('Fault picks per line')
        ax5.set_title('Fault strike')
        ax6.set_title('Fault dip')
    
        fig.suptitle(f'{pngfiles[jj]}')
        fig.tight_layout()
        fig.savefig(png + f'QC_{pngfiles[jj]}')

        figs.append(fig)
        
    return figs

def plot_fault_tri_surf(ax, flt, key_c, **kwargs):
    """PLot a triangulated fault surface """
    
    scl = kwargs.get('scl', 1e-3)
    kt  = kwargs.get('kt', 0)
    vmin = kwargs.get('vmin', -1)
    vmax = kwargs.get('vmax', +1)
    cmap = kwargs.get('cmap', 'viridis')
    kcb = kwargs.get('kcb', False)   # Plot colorbar?
    
    print(kt, vmin, vmax)
    kol_norm = colors.Normalize(vmin=vmin, vmax=vmax)
    mappable = cm.ScalarMappable(norm=kol_norm, cmap=cmap)
    
    xp = scl*np.concat([w['x'] for w in flt])
    yp = scl*np.concat([w['y'] for w in flt])
    zp = scl*np.concat([w['z'] for w in flt])

    if flt[0][key_c].ndim == 2:
        cpar = np.concat([w[key_c][:,kt] for w in flt])
    else:
        cpar = np.concat([w[key_c] for w in flt])

    # Create the triangulation mesh
    tri = Triangulation(xp, yp)
    face_par = cpar[tri.triangles].mean(axis=1)   
    rgba = mappable.to_rgba(face_par)
    
    surf = ax.plot_trisurf(tri, zp, shade=False)
    surf.set_facecolor(rgba)
    # surf = ax.plot_trisurf(tri, zp, array=face_par, norm=kol_norm,
    #                        edgecolor='none')
    
    if kcb:
        ax.figure.colorbar(mappable, ax=ax, shrink=0.5, label=key_c)
    
    # ax.axis('scaled')
   
def plot_fault_movie(ax, flt_list, key_c, **kwargs):
    """PLot a triangulated fault surface """
    
    scl = kwargs.get('scl', 1e-3)
    vmin = kwargs.get('vmin', None)
    vmax = kwargs.get('vmax', None)
    cmap = kwargs.get('cmap', 'viridis')
    suptit = kwargs.get('suptit', key_c)
    interval = kwargs.get('interval', 200) # time between frames [ms]
    
    print(f'vmin, vmax,cmap = {vmin:.2f}, {vmax:.2f}, {cmap}')
    kol_norm = colors.Normalize(vmin=vmin, vmax=vmax)
    mappable = cm.ScalarMappable(norm=kol_norm, cmap=cmap)
    
    # Internal function for image update
    def update_multi_objects(frame, surf_list, face_list, mappable, head):
        # Loop over every object being tracked
        for idx, surf in enumerate(surf_list):
            # Extract the specific object's data matrix
            obj_matrix = face_list[idx]
            
            # Get the row corresponding to the current frame
            current_frame_data = obj_matrix[frame]
            rgba = mappable.to_rgba(current_frame_data)
            
            # Update attributes for triangulation surface
            surf.set_facecolor(rgba)
            
        head.set_text(f'timestep {frame}')
        
        return surf_list
        
    # Triangulation of each object
    tri_list = []
    xp_list  = []
    yp_list  = []
    zp_list  = []
    face_list = []
    nt = flt_list[0][0][key_c].shape[1]
    for flt in flt_list:
        
        # Triangulation
        xp = scl*np.concat([w['x'] for w in flt])
        yp = scl*np.concat([w['y'] for w in flt])
        zp = scl*np.concat([w['z'] for w in flt])
        tri = Triangulation(xp, yp)
        xp_list.append(xp)
        yp_list.append(yp)
        zp_list.append(zp)
        tri_list.append(tri)
        
        # Face colors for the movie
        ntri = len(tri.triangles)
        face_matrix = np.zeros((nt, ntri))
        for jt in range(nt):
            fpar = np.concat([w[key_c][:,jt] for w in flt]) 
            face_matrix[jt,:] = fpar[tri.triangles].mean(axis=1).copy()
        
        face_list.append(face_matrix)

    # Initialize the image
    surf_list = []
    nflt = len(face_list)
    for jj in range(nflt):
        
        rgba = mappable.to_rgba(face_list[jj][0,:])
        surf = ax.plot_trisurf(tri_list[jj], zp_list[jj], shade=False)
        surf.set_facecolor(rgba)
        surf_list.append(surf)

    jt = 0
    head = ax.set_title(f'timestep {jt}')
    ax.figure.colorbar(mappable, ax=ax, shrink=0.5, label=key_c)

    # Equal scales on x,y,z
    ax.axis('scaled')
    ax.figure.suptitle(suptit)
    
    # Make the movie
    ani = animation.FuncAnimation(
        ax.figure,
        update_multi_objects,
        frames=nt,
        fargs=(surf_list, face_list, mappable, head),  # Pass both lists into fargs
        interval=interval,
        blit=False
               )

    return ani
    
    
    
    # if kcb:
    #     ax.figure.colorbar(surf, ax=ax, label=key_c)
    
    
    
    
    