# -*- coding: utf-8 -*-
"""
Created on Wed Oct 21 14:07:05 2026

@author: Thomas Veerman
"""


"""
AUTHOR: Thomas Veerman, 2025
DESCRIPTION: 
   The output of various inputs is compared between the Python model and Fortran TR2004. 
   Users can play around with different inputs by changing RUN_VAR and the values defined below it.
   Results are visualized automatically based on the chosen input variable.
   Many per-fraction parameters are only output for the last fraction in Fortran, and so only visualized in SF-mode
   The range of input variables and visualizations is not exhaustive, but can easily be extended. Adjustment of parsing code may be required.
   
   This script was used to ensure output parity between the Fortran and Python versions of the model.

"""


import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import subprocess

# Import parsing functions
from parseTR2004_python import parse_tr2004_python
from buildTR2004_fortran import build_tr2004_input#, parse_tr2004_output, summarize_fortran
from parseTR2004_fortran import parse_tr2004_fortran_sf, parse_tr2004_fortran_mf, map_for_to_py
# from parseTR2004_combine import update_results_row

# Import model function
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from main.TR2004 import TR2004

# Plot function
def plot_profile_arrows(ax, x, z, n_arrows=10, line_kwargs=None, arrow_kwargs=None):
    """
    Plot a vertical profile (x as a function of z) with horizontal arrows
    pointing from the y-axis (x=0) to the curve.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to plot on.
    x : array-like
        Profile quantity (horizontal axis).
    z : array-like
        Vertical coordinate (y-axis values).
    n_arrows : int
        Number of arrows, evenly spaced in z.
    line_kwargs : dict, optional
        Passed to ax.plot (e.g. color, lw, ls).
    arrow_kwargs : dict, optional
        Passed to ax.annotate's arrowprops (e.g. color, lw, arrowstyle).
    """
    x, z = np.asarray(x), np.asarray(z)
    line_kwargs = {} if line_kwargs is None else dict(line_kwargs)
    arrow_kwargs = {} if arrow_kwargs is None else dict(arrow_kwargs)

    # Profile line
    ax.plot(x, z, **line_kwargs)

    # Arrow defaults (user kwargs override)
    arrowprops = dict(arrowstyle="-|>", color="k", lw=1.0, shrinkA=0, shrinkB=0)
    arrowprops.update(arrow_kwargs)

    # Evenly spaced arrow positions in z, interpolate x there
    order = np.argsort(z)
    z_arr = np.linspace(z.min()+0.02, z.max(), n_arrows)
    x_arr = np.interp(z_arr, z[order], x[order])*0.995

    for zi, xi in zip(z_arr, x_arr):
        ax.annotate("", xy=(xi, zi), xytext=(0, zi),
                    arrowprops=arrowprops)

    return ax
#%%
plt.close('all')


# Other helper functions
def angle_to_north(Ur, Vr):
	angle_rad = np.arctan2(Ur, Vr)
	angle_deg = np.degrees(angle_rad)
	return (angle_deg + 360) % 360

def _as_scalar(value):
    if np.isscalar(value):
        return value
    if isinstance(value, (str, bytes)):
        return value
    try:
        arr = np.asarray(value)
        if arr.size == 1:
            return arr.item()
    except Exception:
        return None
    return None

def _is_1d_array(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(value)
            return arr.ndim == 1 and arr.size > 1
        except Exception:
            return False
    return False

def _store_frac_columns(df, run_val, base_key, model, values):
    arr = np.asarray(values, dtype=float)
    for idx, val in enumerate(arr, start=1):
        col = (f"{base_key}_{idx}", model)
        if col not in df.columns:
            df[col] = np.nan
        df.loc[run_val, col] = val

print('Preparing parameters...')

# # ---------------------------------------------------------------------------
# # Generic run variable configuration
# # Choose which external parameter to sweep: 'PHI','VR','UR','HS','TP'
# # ---------------------------------------------------------------------------
# RUN_VAR = 'VR'  # Change this to sweep another variable from the list

# # Default base values (can be tuned, but Fortran may not handle some combinations)
# PHI_base = 0.0            # deg
# VR_base = 0.3               # m/s
# UR_base = 0.0               # m/s (undertow)
# HS_base = 0.2               # m
# TP_base = 5.0               # s
# d_base = 5.0                # m water depth

# # Define the sequence of values for the chosen run variable
# if RUN_VAR == 'PHI':
# 	run_values = np.arange(0, 185, 5)
# elif RUN_VAR == 'VR':
# 	run_values = np.linspace(0.05, 0.6, 20)
# elif RUN_VAR == 'UR':
# 	run_values = np.linspace(-0.3, 0.3, 13)
# elif RUN_VAR == 'HS':
# 	run_values = np.linspace(0.5, 2.0, 11)
# elif RUN_VAR == 'TP':
# 	run_values = np.linspace(1.0, 16.0, 31)
# else:
# 	raise ValueError(f"Unsupported RUN_VAR {RUN_VAR}")

# n_runs = len(run_values)

# # Build per-run arrays for all physical parameters (constant unless chosen variable)
# PHI_arr = np.full(n_runs, PHI_base)
# VR_arr = np.full(n_runs, VR_base)
# UR_arr = np.full(n_runs, UR_base)
# Hs_arr = np.full(n_runs, HS_base)
# TP_arr = np.full(n_runs, TP_base)
# d_arr = np.full(n_runs, d_base)

# if RUN_VAR == 'PHI':
# 	PHI_arr = run_values
# elif RUN_VAR == 'VR':
# 	VR_arr = run_values
# elif RUN_VAR == 'UR':
# 	UR_arr = run_values
# elif RUN_VAR == 'HS':
# 	Hs_arr = run_values
# elif RUN_VAR == 'TP':
# 	TP_arr = run_values

# # Meta labels for plotting
# run_label_map = {
# 	'PHI': 'Wave-current angle [deg]',
# 	'VR': 'Current velocity VR [m/s]',
# 	'UR': 'Undertow velocity UR [m/s]',
# 	'HS': 'Significant wave height Hs [m]',
# 	'TP': 'Peak wave period Tp [s]'
# }
# x_label = run_label_map.get(RUN_VAR, RUN_VAR)

# =============================================================================
# Define other input parameters
# =============================================================================


NS = 1 # set to 1 to run single-fraction
D10 = 120e-6
D50 = 250e-6
D90 = 400e-6   
PCLAY = 0
RTYPE = 3
FCR = 1.0
TE = 15.0
SA = 30
rhos = 2650

#%%
# =============================================================================
# RUN FORTRAN AND PYTHON MODELS
# =============================================================================
flowVelocities = np.arange(0, 1.01, 0.01)
run_values = flowVelocities
waveHeights = 0.01, 0.4, 0.7
phi = 90
d = 2
TP = 5


# fig, axes = plt.subplots(1,3, figsize=(18,5)) # for if including qs_asym
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False}),# "axes.grid": True,
                         # "grid.color": "#e4e3df", "grid.linewidth": 0.6, "legend.frameon": False})
fig, axes = plt.subplots(1,3, figsize=(18,5))
fig.suptitle(fr'$T_p$= {TP} s  $d$= {d} m  $\phi$= {phi}$\degree$'+r'  $d_{50}$= '+fr'{int(D50*1e6)} $\mu$m', fontsize=14)
linestyles = ['--', '-.', '-']

for Hs, linestyle in list(zip(waveHeights, linestyles)):

    # Storage dicts for collecting output per run_val
    profiles = {}
    pix = 0 # index for storing profiles
    single_values = pd.DataFrame(index=run_values, dtype=float)
    
    # Loop over the chosen run variable
    for i, run_val in enumerate(run_values):
        # Current physical parameters for this iteration
        VR = flowVelocities[i]
        UR = 0
    	
        # Write TR2004INPUT.TXT with build_tr2004_input
        TR2004input = build_tr2004_input(
 			mode='single',
 			HD=d, VR=VR, UR=UR, HS=Hs, TP=TP, PHI=phi,
 			D10=D10, D50=D50, D90=D90, PCLAY=PCLAY, RTYPE=RTYPE, FCR=FCR, TE=TE, SA=SA
  		)

        with open('TR2004INPUT.TXT', 'w') as f:
            f.write(TR2004input)
    
    	# Run Fortran model (assumes TR2004batch02.exe in working directory / PATH)
        subprocess.call('TR2004batch02.exe', shell=True)
    
    	# Read Fortran OUT and parse once via dedicated parser
        for_sv, for_prof = parse_tr2004_fortran_sf('TR2004.OUT')
           
        # Remap dict key names so fortran and python output will match names
        # The list of mapped variables is not exhaustive yet
        for_sv, for_prof = map_for_to_py(for_sv, for_prof)    
        
        # print(f'Iteration {i+1}/{n_runs}: {RUN_VAR}={run_val} (PHI={phi})')
    
    # =============================================================================
    # Run Python model with all extra options disabled for 1:1 comparison
    # =============================================================================
        Times = np.arange(0, 2, 1)
        nrofsigmalevels = 50
        # Python model directional components aligned as two equal components of the Fortran 'VR'
        Vr = np.ones_like(Times) * VR * np.sin(np.radians(45))
        Ur = np.ones_like(Times) * VR * np.sin(np.radians(45))
        salt = SA #* np.ones((len(Times), nrofsigmalevels))
        data = TR2004(
    			Times=Times,
    			Hs=np.ones_like(Vr)*Hs,
    			Tp=np.ones_like(Vr)*TP,
    			Vr=Vr,
    			Ur=Ur,
    			Hdirto=((angle_to_north(Ur, Vr)-phi)%360)*np.ones_like(Vr),
    			Undertow=np.ones_like(Vr)*UR,
    			d=np.ones_like(Vr)*d,
    			salt=salt,
    			nfracs=NS,
    			D10=D10,
    			D50=D50,
    			D90=D90,
    			pclay=PCLAY,
                roughType='CoastalSea',
    			compute_undertow=False,
    			keepwavesignal=True,
    			nrofsigmalevels=nrofsigmalevels,
    			iz=np.arange(1, nrofsigmalevels+1),
    			Shields_Soulsby=False,
    			wss_method='VanRijn',
               wave_asymmetry_method = 'IH',
               checkwaverealism=True
    		)
            
    
        # Parse python model output
        py_sv, py_prof = parse_tr2004_python(data)
    
        # Store results of profiles in dict (string index)
        profiles[str(pix)] = {
            'Python': py_prof,
            'TR2004': for_prof
        }
        pix = pix + 1 # update profile index
    
        # Store results of single values in dataframe indexed by run_val and with multiindex columns (model, variable)
        all_keys = sorted(set(py_sv.keys()) | set(for_sv.keys()))
        if single_values.columns.empty:
            cols = pd.MultiIndex.from_product([all_keys, ['Python', 'TR2004']], names=['quantity', 'model'])
            single_values = single_values.reindex(columns=cols)
        else:
            existing_keys = set(single_values.columns.get_level_values('quantity'))
            new_keys = [k for k in all_keys if k not in existing_keys]
            if new_keys:
                new_cols = pd.MultiIndex.from_product([new_keys, ['Python', 'TR2004']], names=['quantity', 'model'])
                single_values = pd.concat(
                    [single_values, pd.DataFrame(index=single_values.index, columns=new_cols, dtype=float)],
                    axis=1
                )
    
        for key in all_keys:
            py_raw = py_sv.get(key)
            if _is_1d_array(py_raw):
                _store_frac_columns(single_values, run_val, key, 'Python', py_raw)
            else:
                py_val = _as_scalar(py_raw)
                if py_val is not None:
                    single_values.loc[run_val, (key, 'Python')] = py_val
    
            if key in for_sv:
                for_raw = for_sv.get(key)
                if _is_1d_array(for_raw):
                    _store_frac_columns(single_values, run_val, key, 'TR2004', for_raw)
                else:
                    for_val = _as_scalar(for_raw)
                    if for_val is not None:
                        single_values.loc[run_val, (key, 'TR2004')] = for_val
           
        
    # Shape check
    for k, v in data.items():
        print(f"{k}: {v.shape if hasattr(v, 'shape') else len(v) if hasattr(v, '__len__') else 'No dimensions'}")
    
    for ax, trtype, lbl in list(zip(axes.flatten(), ['qs_dint', 'qb', 'qs_asym'], ['q$_{s,c}$ (kg m$^{-2}$ s$^{-1}$)', 'q$_b$ (kg m$^{-2}$ s$^{-1})$', 'q$_{s,w}$ (kg m$^{-2}$ s$^{-1}$)'])):
        ax.plot(flowVelocities, single_values[(trtype, 'TR2004')], color='b', linewidth=4)
        ax.plot(flowVelocities, single_values[(trtype, 'Python')], color='orange', linestyle=linestyle, linewidth=1.75, label=f'$H_s$ = {Hs} m')
        ax.set_xlabel('Flow velocity (m s$^{-1}$)', fontsize=13)
        ax.set_ylabel(lbl, fontsize=13)
        lgnd = ax.legend(loc='best')
        handles, labels = ax.get_legend_handles_labels()
        handles.append(plt.Line2D([0], [0], color='b', lw=3, linestyle='-'))
        labels.append('TR2004 Fortran')
        legend = ax.legend(handles, labels, loc='best', fontsize=11)

for ax in axes.flatten():
        ax.set_xticklabels(ax.get_xticklabels(), fontsize=12)
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=12)
        ax.grid(True, linewidth=1, color="#e4e3df", zorder=1)
plt.tight_layout()
plt.savefig('validation_qs_qb_coarse.png', dpi=300)

#%% Plot with arrows

fig, axes = plt.subplots(1,3, figsize=(18,6))

z=profiles['20']['Python']['z']

axes[0].set_title('Equilibrium velocity profile', fontsize=16)
x=profiles['20']['Python']['Vz']
plot_profile_arrows(axes[0], x=x, z=z, n_arrows=12, line_kwargs={'linewidth':5}, arrow_kwargs={'lw':2})
axes[0].set_xlim([0, 0.9])
axes[0].set_xlabel('U (m/s)', fontsize=16)

axes[1].set_title('Equilibrium concentration profile', fontsize=16)
x=profiles['20']['Python']['csand']
plot_profile_arrows(axes[1], x=x, z=z, n_arrows=0, line_kwargs={'linewidth':5, 'color':'r'}, arrow_kwargs={'lw':2})
axes[1].set_xlim([0, max(x)*1.05])
axes[1].set_xlabel('C (kg/m$^3$)', fontsize=16)

axes[2].set_title('Suspended transport profile', fontsize=16)
x=profiles['20']['Python']['qsy']
plot_profile_arrows(axes[2], x=x, z=z, n_arrows=12, line_kwargs={'linewidth':5, 'color':'g'}, arrow_kwargs={'lw':2})
axes[2].set_xlim([0, max(x)*1.05])
axes[2].set_xlabel('q$_s$ (kg/m/s$^2$)', fontsize=16)

for ax in axes.flatten():
    ax.set_ylim([0, max(z)*1.05])

    ax.set_xticklabels(ax.get_xticklabels(), fontsize=13)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=13)
    ax.set_ylabel('Height above bed (m)', fontsize=16)
    for axis in ['top','bottom','left','right']:
        ax.spines[axis].set_linewidth(1.5)

plt.tight_layout()
plt.savefig('profiles_demo.png', dpi=300)

