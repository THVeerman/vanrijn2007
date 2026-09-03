"""
AUTHOR: Thomas Veerman, 2025
DESCRIPTION: 
   Compares the Isobe-Horikawa (IH) and Ruessink (RUE) wave asymmetry methods in the Python TR2004 model.
   Users can sweep any of the supported input variables; results are visualized automatically.
   The range of input variables and visualizations is not exhaustive but can easily be extended.
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import parsing functions
from parseTR2004_python import parse_tr2004_python

# Import model function
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from main.TR2004 import TR2004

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

# ---------------------------------------------------------------------------
# Generic run variable configuration
# Choose which external parameter to sweep: 'PHI','VR','UR','HS','TP'
# ---------------------------------------------------------------------------
RUN_VAR = 'HS'  # Change this to sweep another variable

# Default base values (can be tuned)
PHI_base = 180.0            # deg
VR_base = 0.25               # m/s
UR_base = 0.0               # m/s (undertow)
HS_base = 1.0               # m
TP_base = 5.0               # s
d_base = 2.0                # m water depth

# Define the sequence of values for the chosen run variable
if RUN_VAR == 'PHI':
    run_values = np.arange(0, 195, 15)
elif RUN_VAR == 'VR':
    run_values = np.linspace(0.1, 0.6, 11)
elif RUN_VAR == 'UR':
    run_values = np.linspace(-0.3, 0.3, 13)
elif RUN_VAR == 'HS':
    run_values = np.linspace(0.1, 2.0, 100)
elif RUN_VAR == 'TP':
    run_values = np.linspace(3.0, 10.0, 15)
elif RUN_VAR == 'd':
    run_values = np.linspace(10.0, 0.5, 20)
else:
    raise ValueError(f"Unsupported RUN_VAR {RUN_VAR}")

n_runs = len(run_values)

# Build per-run arrays for all physical parameters (constant unless chosen variable)
PHI_arr = np.full(n_runs, PHI_base)
VR_arr = np.full(n_runs, VR_base)
UR_arr = np.full(n_runs, UR_base)
Hs_arr = np.full(n_runs, HS_base)
TP_arr = np.full(n_runs, TP_base)
d_arr = np.full(n_runs, d_base)

if RUN_VAR == 'PHI':
    PHI_arr = run_values
elif RUN_VAR == 'VR':
    VR_arr = run_values
elif RUN_VAR == 'UR':
    UR_arr = run_values
elif RUN_VAR == 'HS':
    Hs_arr = run_values
elif RUN_VAR == 'TP':
    TP_arr = run_values
elif RUN_VAR == 'd':
    d_arr = run_values
    
# Meta labels for plotting
run_label_map = {
    'PHI': 'Wave-current angle [deg]',
    'VR': 'Current velocity VR [m/s]',
    'UR': 'Undertow velocity UR [m/s]',
    'HS': 'Significant wave height Hs [m]',
    'TP': 'Peak wave period Tp [s]'
}
x_label = run_label_map.get(RUN_VAR, RUN_VAR)

method_list = ['IH', 'RUE']
outDict = {}


for method in method_list:
      
      # Initialize storage for this method combination
      key = f'{method}'
      outDict[key] = {'results': None, 'ubwfor': [], 'ubwback': [], 'DS': [], 'CA': [], 'UBWr': [], 'ub': [], 'qbx': [], 'qby': [], 'qsx': [], 'qsy': [], 'qs_asymx': [], 'qs_asymy': []}
      
   
      NS = 1
      DSI = [50e-6, 70e-6, 150e-6, 200e-6, 300e-6]
      PSI = [0.2, 0.2, 0.2, 0.2, 0.2]
      D50 = 200e-6
      D10 = 70e-6
      D90 = 300e-6
      if NS == 1:
          fractions = [D10, D50, D90]
      else:
          fractions = list(zip(DSI, PSI))
      PCLAY = 0
      RTYPE = 3
      FCR = 1.0
      TE = 15.0
      SA = 30
      rhos = 2650
      
      single_values = pd.DataFrame(index=run_values, dtype=float)
      profiles = {}
      pix = 0  # index for storing profiles
      
      # Loop over the chosen run variable
      for i, run_val in enumerate(run_values):
        # Current physical parameters for this iteration
        phi = PHI_arr[i]
        VR = VR_arr[i]
        UR = UR_arr[i]
        Hs = Hs_arr[i]
        TP = TP_arr[i]
        d = d_arr[i]
      
        print(f'Iteration {i+1}/{n_runs}: {RUN_VAR}={run_val} (PHI={phi})')
      
      
        # Run Python model -> keep as is!
        Times = np.arange(0, 1, 1)
        nrofsigmalevels = 50
        # Python model directional components aligned as two equal components of the Fortran 'VR'
        Vr = np.ones_like(Times) * VR * 0 #* np.sin(np.radians(45)) NO FLOW in Y direction, and PHI=90, so imagine onshore waves to an E-W directed beach line
        Ur = np.ones_like(Times) * VR # * np.sin(np.radians(45)) 
        salt = SA #* np.ones((len(Times), nrofsigmalevels))
        if NS == 1:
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
                  DSI=DSI,
                  pclay=PCLAY,
                  compute_undertow=False,
                  keepwavesignal=True,
                  nrofsigmalevels=nrofsigmalevels,
                  iz=np.arange(1, nrofsigmalevels+1),
                  Shields_Soulsby=False,
                  wss_method='VanRijn',
                  wave_asymmetry_method=method, #IH or RUE
              )
        else:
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
                  D10=None,   # Let the equations fill these in, like in TR2004
                  D50=None,
                  D90=None,
                  DSI=DSI,
                  pfracs=PSI,
                  pclay=PCLAY,
                  compute_undertow=False,
                  keepwavesignal=True,
                  nrofsigmalevels=nrofsigmalevels,
                  iz=np.arange(1, nrofsigmalevels+1),
                  Shields_Soulsby=False,
                  wss_method='VanRijn',
                  wave_asymmetry_method=method, #IH or RUE
              )
             
      
        # Store specific arrays directly from Python output
        outDict[method]['ubwfor'].append(data['Ubwfor'])
        outDict[method]['ubwback'].append(data['Ubwback'])
        outDict[method]['DS'].append(data['DS'])
        outDict[method]['CA'].append(data['CA'])
        outDict[method]['UBWr'].append(data['UBWr'])
        outDict[method]['ub'].append(np.sqrt(data['ubx']**2 + data['uby']**2))
        outDict[method]['qbx'].append(float(data['qbx']))
        outDict[method]['qby'].append(float(data['qby']))
        outDict[method]['qsx'].append(float(data['qsx_dint']))
        outDict[method]['qsy'].append(float(data['qsy_dint']))
        outDict[method]['qs_asymx'].append(float(data['qs_asymx']))
        outDict[method]['qs_asymy'].append(float(data['qs_asymy']))
        
        # Parse Python model output
        py_sv, py_prof = parse_tr2004_python(data)

        # Store profiles
        profiles[str(pix)] = py_prof
        pix += 1

        # Store single values in DataFrame (one column per quantity)
        all_keys = sorted(py_sv.keys())
        if single_values.columns.empty:
            single_values = single_values.reindex(columns=all_keys)
        else:
            new_keys = [k for k in all_keys if k not in single_values.columns]
            for k in new_keys:
                single_values[k] = np.nan

        for key in all_keys:
            py_raw = py_sv.get(key)
            if _is_1d_array(py_raw):
                arr = np.asarray(py_raw, dtype=float)
                for idx, val in enumerate(arr, start=1):
                    col = f"{key}_{idx}"
                    if col not in single_values.columns:
                        single_values[col] = np.nan
                    single_values.loc[run_val, col] = val
            else:
                py_val = _as_scalar(py_raw)
                if py_val is not None:
                    single_values.loc[run_val, key] = py_val

      # store results for this method
      outDict[method]['results'] = single_values
      
          
#%% Plotting
plt.close('all')
outDict1=outDict

colors = ['r', 'b', 'r', 'b']
linestyles = ['-', '-', '--', '--']

if RUN_VAR == 'HS':
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(f'd={d_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      qsasym = np.sqrt(np.array(outDict1[f'{method}']['qs_asymx'])**2 + np.array(outDict1[f'{method}']['qs_asymy'])**2)
      plt.plot(Hs_arr, qsasym, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.xlabel('Input Hs')
      plt.ylabel('$Qs_{asym}$ [kg/m/s]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(f'd={d_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      qs = np.sqrt(np.array(outDict1[f'{method}']['qsx'])**2 + np.array(outDict1[f'{method}']['qsy'])**2)
      plt.plot(Hs_arr, qs, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.xlabel('Input Hs')
      plt.ylabel('$Qs_{current}$ [kg/m/s]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(f'd={d_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      qb= np.sqrt(np.array(outDict1[f'{method}']['qbx'])**2 + np.array(outDict1[f'{method}']['qby'])**2)
      plt.plot(Hs_arr, qb, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.xlabel('Input Hs')
      plt.ylabel('$Qb$ [kg/m/s]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)      
      
      
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(f'd={d_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      ubwfor = outDict1[f'{method}']['ubwfor']
      plt.plot(Hs_arr, ubwfor, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.xlabel('Input Hs')
      plt.ylabel('ubwfor [m/s]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      
   
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(f'd={d_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      ubwback = outDict1[f'{method}']['ubwback']
      plt.plot(Hs_arr, ubwback, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.xlabel('Input Hs')
      plt.ylabel('ubwback [m/s]')
      #      #      plt.ylim([-5,5])


      plt.legend()
      plt.grid(True)
      
   
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(r'$\frac{ubwfor}{ubwback}$' + f' | d={d_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      ubwfor = np.array(outDict1[f'{method}']['ubwfor'])
      ubwback = np.array(outDict1[f'{method}']['ubwback'])
      plt.plot(Hs_arr, ubwfor/ubwback, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.xlabel('Input Hs')
      plt.ylabel(r'$\frac{ubwfor}{ubwback}$ [-]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      
      
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(r'$\frac{u_{on}^{4} - u_{off}^{4}}{u_{on}^{3} + u_{off}^{3}}$' + f' | d={d_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      ubwfor = np.array(outDict1[f'{method}']['ubwfor'])
      ubwback = np.array(outDict1[f'{method}']['ubwback'])
      u_var = (ubwfor**4-ubwback**4) / (ubwfor**3+ubwback**3)
      plt.plot(Hs_arr, u_var, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.xlabel('Input Hs')
      plt.ylabel(r'$\frac{u_{on}^{4} - u_{off}^{4}}{u_{on}^{3} + u_{off}^{3}}$ [-]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      
   
#%%
# Plot if depth is the run_var
if RUN_VAR == 'd':
   plt.close('all')
   
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(f'Hs={HS_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      qsasym = outDict1[f'{method}']['results']['qs_asym']
      plt.plot(d_arr, qsasym, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.scatter(d_arr[HS_base/d_arr > 0.75], qsasym[HS_base/d_arr > 0.75 ], marker = 'x', color='k')
      plt.xlabel('depth [m]')
      plt.ylabel('Qs_asym [kg/m/s]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      
      
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(f'Hs={HS_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      ubwfor = np.array(outDict1[f'{method}']['ubwfor'])
      plt.plot(d_arr, ubwfor, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.scatter(d_arr[HS_base/d_arr > 0.75], ubwfor[HS_base/d_arr > 0.75 ], marker = 'x', color='k')
      plt.xlabel('depth [m]')
      plt.ylabel('ubwfor [m/s]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      

   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(f'Hs={HS_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      ubwback = np.array(outDict1[f'{method}']['ubwback'])
      plt.plot(d_arr, ubwback, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.scatter(d_arr[HS_base/d_arr > 0.75], ubwback[HS_base/d_arr > 0.75 ], marker = 'x', color='k')
      plt.xlabel('depth [m]')
      plt.ylabel('ubwback [m/s]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      

   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(r'$\frac{ubwfor}{ubwback}$' + f' | Hs={HS_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      ubwfor = np.array(outDict1[f'{method}']['ubwfor'])
      ubwback = np.array(outDict1[f'{method}']['ubwback'])
      u_var = np.array(ubwfor/ubwback)
      plt.plot(d_arr, u_var, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.scatter(d_arr[HS_base/d_arr > 0.75], u_var[HS_base/d_arr > 0.75 ], marker = 'x', color='k')
      plt.xlabel('depth [m]')
      plt.ylabel(r'$\frac{ubwfor}{ubwback}$ [-]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      
      
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(r'$\frac{u_{on}^{4} - u_{off}^{4}}{u_{on}^{3} + u_{off}^{3}}$' + f' | Hs={HS_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      ubwfor = np.array(outDict1[f'{method}']['ubwfor'])
      ubwback = np.array(outDict1[f'{method}']['ubwback'])
      u_var = (ubwfor**4-ubwback**4) / (ubwfor**3+ubwback**3)
      plt.plot(d_arr, u_var, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.scatter(d_arr[HS_base/d_arr > 0.75], u_var[HS_base/d_arr > 0.75 ], marker = 'x', color='k')
      plt.xlabel('depth [m]')
      plt.ylabel(r'$\frac{u_{on}^{4} - u_{off}^{4}}{u_{on}^{3} + u_{off}^{3}}$ [-]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      
      
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(r'$(\frac{u_{on} + u_{off}}{2})^{2}$' + f' | Hs={HS_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      ubwfor = np.array(outDict1[f'{method}']['ubwfor'])
      ubwback = np.array(outDict1[f'{method}']['ubwback'])
      u_var = ((ubwfor + ubwback) / (2))**2
      plt.plot(d_arr, u_var, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.scatter(d_arr[HS_base/d_arr > 0.75], u_var[HS_base/d_arr > 0.75 ], marker = 'x', color='k')
      plt.xlabel('depth [m]')
      plt.ylabel(r'$(\frac{u_{on} + u_{off}}{2})^{2}$ [m/s]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      
      
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(f'DS | Hs={HS_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      DS = np.array(outDict1[f'{method}']['DS'])
      plt.plot(d_arr, DS, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.scatter(d_arr[HS_base/d_arr > 0.75], DS[HS_base/d_arr > 0.75 ], marker = 'x', color='k')
      plt.xlabel('depth [m]')
      plt.ylabel(r'DS [m]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
   
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(f'CA | Hs={HS_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      CA = np.sum(np.array(outDict1[f'{method}']['CA']),axis=1).squeeze()
      plt.plot(d_arr, CA, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.scatter(d_arr[HS_base/d_arr > 0.75], CA[HS_base/d_arr > 0.75 ], marker = 'x', color='k')
      plt.xlabel('depth [m]')
      plt.ylabel(r'CA [kg/m3]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      (0.5 * ubwfor**3 + 0.5 * ubwback**3 )**(1/3)
      
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(f'UBWr | Hs={HS_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      UBWr = np.array(outDict1[f'{method}']['UBWr']).squeeze()
      plt.plot(d_arr, UBWr, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.scatter(d_arr[HS_base/d_arr > 0.75], UBWr[HS_base/d_arr > 0.75 ], marker = 'x', color='k')
      plt.xlabel('depth [m]')
      plt.ylabel('UBWr')
      # plt.ylabel(r'$(0.5*u_{on}^{3} + 0.5*u_{off}^{3})^{1/3}$ [m/s]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      
      
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(r'$u_{stream}$' + f' | Hs={HS_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      ub = np.array(outDict1[f'{method}']['ub'])
      plt.plot(d_arr, ub, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.scatter(d_arr[HS_base/d_arr > 0.75], ub[HS_base/d_arr > 0.75 ], marker = 'x', color='k')
      plt.xlabel('depth [m]')
      plt.ylabel(r'$u_{stream}$ [m/s]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      
            
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(r'$qbx$' + f' | Hs={HS_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      qbx = np.array(outDict1[f'{method}']['qbx'])[:,:,0][:,0]
      plt.plot(d_arr, qbx, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.scatter(d_arr[HS_base/d_arr > 0.75], qbx[HS_base/d_arr > 0.75 ], marker = 'x', color='k')
      plt.xlabel('depth [m]')
      plt.ylabel(r'$qbx$ [kg/m/s2]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)
      
            
   plt.figure(figsize=[10,5])
   for i, method in enumerate(method_list):
      plt.title(r'$qby$' + f' | Hs={HS_base}m, Vr={VR_base}m/s, Tp={TP_base}s, d10,50,90=[{D10*1e6:.0f},{D50*1e6:.0f},{D90*1e6:.0f}] mu')
      qby = np.array(outDict1[f'{method}']['qby'])[:,:,0][:,0]
      plt.plot(d_arr, qby, label=f'{method}', color=colors[i], linestyle=linestyles[i])
      plt.scatter(d_arr[HS_base/d_arr > 0.75], qby[HS_base/d_arr > 0.75 ], marker = 'x', color='k')
      plt.xlabel('depth [m]')
      plt.ylabel(r'$qby$ [kg/m/s2]')
      #      plt.ylim([-5,5])

      plt.legend()
      plt.grid(True)