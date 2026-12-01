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

# ---------------------------------------------------------------------------
# Generic run variable configuration
# Choose which external parameter to sweep: 'PHI','VR','UR','HS','TP'
# ---------------------------------------------------------------------------
RUN_VAR = 'HS'  # Change this to sweep another variable from the list

# Default base values (can be tuned, but Fortran may not handle some combinations)
PHI_base = 0.0            # deg
VR_base = 0.3               # m/s
UR_base = 0.0               # m/s (undertow)
HS_base = 0.5               # m
TP_base = 5.0               # s
d_base = 2.0                # m water depth

# Define the sequence of values for the chosen run variable
if RUN_VAR == 'PHI':
	run_values = np.arange(0, 185, 5)
elif RUN_VAR == 'VR':
	run_values = np.linspace(0.05, 0.6, 20)
elif RUN_VAR == 'UR':
	run_values = np.linspace(-0.3, 0.3, 13)
elif RUN_VAR == 'HS':
	run_values = np.linspace(0.5, 2.0, 11)
elif RUN_VAR == 'TP':
	run_values = np.linspace(1.0, 16.0, 31)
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

# Meta labels for plotting
run_label_map = {
	'PHI': 'Wave-current angle [deg]',
	'VR': 'Current velocity VR [m/s]',
	'UR': 'Undertow velocity UR [m/s]',
	'HS': 'Significant wave height Hs [m]',
	'TP': 'Peak wave period Tp [s]'
}
x_label = run_label_map.get(RUN_VAR, RUN_VAR)

# =============================================================================
# Define other input parameters
# =============================================================================

NS = 5 # set to 1 to run single-fraction
# Used if NS>1
DSI = [50e-6, 70e-6, 100e-6, 175e-6, 250e-6] 
PSI = [0.2, 0.2, 0.2, 0.2, 0.2]
# Used if NS = 1
D10 = 100e-6
D50 = 150e-6
D90 = 250e-6
# D10 = 30e-6
# D50 = 40e-6
# D90 = 60e-6
if NS == 1:
	fractions = [D10, D50, D90]
else:
	fractions = list(zip(DSI, PSI))
    
PCLAY = 90
RTYPE = 3
FCR = 1.0
TE = 15.0
SA = 30
rhos = 2650

#%%
# =============================================================================
# RUN FORTRAN AND PYTHON MODELS
# =============================================================================

# Storage dicts for collecting output per run_val
profiles = {}
pix = 0 # index for storing profiles
single_values = pd.DataFrame(index=run_values, dtype=float)

# Loop over the chosen run variable
for i, run_val in enumerate(run_values):
    # Current physical parameters for this iteration
    phi = PHI_arr[i]
    VR = VR_arr[i]
    UR = UR_arr[i]
    Hs = Hs_arr[i]
    TP = TP_arr[i]
    d = d_arr[i]
	
    # Write TR2004INPUT.TXT with build_tr2004_input
    mode = 'single' if NS == 1 else 'multi'
    if NS == 1:
        TR2004input = build_tr2004_input(
			mode,
			HD=d, VR=VR, UR=UR, HS=Hs, TP=TP, PHI=phi,
			D10=D10, D50=D50, D90=D90, PCLAY=PCLAY, RTYPE=RTYPE, FCR=FCR, TE=TE, SA=SA
		)
    else:
        TR2004input = build_tr2004_input(
			mode,
			HD=d, VR=VR, UR=UR, HS=Hs, TP=TP, PHI=phi,
			DSI=DSI, PSI=PSI, PCLAY=PCLAY, RTYPE=RTYPE, FCR=FCR, TE=TE, SA=SA
		)
    with open('TR2004INPUT.TXT', 'w') as f:
        f.write(TR2004input)

	# Run Fortran model (assumes TR2004batch02.exe in working directory / PATH)
    subprocess.call('TR2004batch02.exe', shell=True)

	# Read Fortran OUT and parse once via dedicated parser
    if NS == 1:
        for_sv, for_prof = parse_tr2004_fortran_sf('TR2004.OUT')
    elif NS > 1: 
        for_sv, for_prof = parse_tr2004_fortran_mf('TR2004.OUT')
       
    # Remap dict key names so fortran and python output will match names
    # The list of mapped variables is not exhaustive yet
    for_sv, for_prof = map_for_to_py(for_sv, for_prof)    
    
    print(f'Iteration {i+1}/{n_runs}: {RUN_VAR}={run_val} (PHI={phi})')

# =============================================================================
# Run Python model with all extra options disabled for 1:1 comparison
# =============================================================================
    Times = np.arange(0, 2, 1)
    nrofsigmalevels = 50
    # Python model directional components aligned as two equal components of the Fortran 'VR'
    Vr = np.ones_like(Times) * VR * np.sin(np.radians(45))
    Ur = np.ones_like(Times) * VR * np.sin(np.radians(45))
    salt = SA #* np.ones((len(Times), nrofsigmalevels))
    if NS == 1: # single-fraction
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
		)
        
    else: # multi-fraction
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
            # D10=10e-6,
            # D50=DSI[2],
            # D90=350e-6,
			DSI=DSI,     # no d10, d50, d90 specified -> computed inside model from fractions
			pfracs=PSI,
			pclay=PCLAY,
			compute_undertow=False,
			keepwavesignal=True,
			nrofsigmalevels=nrofsigmalevels,
			iz=np.arange(1, nrofsigmalevels+1),
			Shields_Soulsby=False,
			wss_method='VanRijn',
            wave_asymmetry_method = 'IH'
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


#%% Plotting

plt.close('all')

linestyles = ['--', '-.', (0, (5, 10)), (0, (1, 1)), ':']

# Plot single values against RUN_VAR
varsToPlot = [['L'], ['Ubw', 'UBWr'], ['Ubwfor', 'Ubwback'], ['RA'], ['RMob'], ['taucw_eff'], ['aR', 'DELw', 'DELm', 'DS']]
titleToPlot = ['Wave length', 'Orbital velocity', 'Orbital velocity forward/backward', 'Roughness', 'Mobility parameter', 'Effective wave-current bottom stress for susp.l.trsp.', 'Bnd layer thickness and ref height']
yLabToPlot = ['L [m]', 'Ubw [m/s]', 'Ubw [m/s]', 'k [m]', 'Ψ [-]', 'τ [Pa]', 'height [m]']
for i, var in enumerate(varsToPlot):
    title = titleToPlot[i]
    plt.figure()
    plt.title(f'{title} (sweep {RUN_VAR})')
    for j in range(len(var)):
        plt.plot(run_values, single_values[(var[j], 'Python')], 'r', label=f'P {var[j]}')
        if var[j] != 'aR':
            plt.plot(run_values, single_values[(var[j], 'TR2004')], 'b', linestyle=linestyles[j], label=f'F {var[j]}')
        elif var[j] == 'aR':
            values = [profiles[str(p)]['TR2004']['z'][0] for p in range(len(profiles))]
            plt.plot(run_values, values, 'b', linestyle=linestyles[j], label=f'F {var[j]}')
    plt.xlabel(x_label)
    plt.ylabel(yLabToPlot[i])
    plt.legend()
    plt.grid()
 

# Plot SF-only values against RUN_VAR
varsToPlot = ['qb', 'qs_dint', 'qsus_tot_dint', 'qs_asym', 'qtot', 'taucr', 'Tcw', 'Dsus', 'wsi', 'CA',  'EBW', 'EMAXW']
titleToPlot = ['Bed load transport', 'Suspended load transport by currents', 'Total susp.l.trsp. incl wave asym.', 'Susp.l.trsp. by wave asymmetry', 'Total transport', 
               'Critical bottom stress', 'Wave-averaged bottomless excess shear', 'Grain diameter of suspended material', 'Fall velocity of suspended material', 
               'Near-bed reference concentration' , 'EBW', 'EMAXW']
yLabToPlot = ['$q_{b}$ [kg/m/s]', '$q_{s}$ [kg/m/s]', '$q_{s,tot}$ [kg/m/s]', '$q_{s,asym}$ [kg/m/s]', '$q_{tot}$ [kg/m/s]', '$τ_{cr}$ [Pa]', '$T_{cw}$ [-]', 
              '$d_{sus}$ [m]', '$w_{s}$ [m/s]', '$C_{a}$ [kg/m^3]' , '', '']
if NS == 1:
    for i, var in enumerate(varsToPlot):
        plt.figure()
        plt.title(f'{titleToPlot[i]} (sweep {RUN_VAR})')
        if var == 'CA':
            plt.plot(run_values, single_values[(var, 'Python')]*2650, 'r', label='Python')
        else:
            plt.plot(run_values, single_values[(var, 'Python')], 'r', label='Python')
        plt.plot(run_values, single_values[(var, 'TR2004')], 'b--', label='Fortran')
        plt.xlabel(x_label)
        plt.ylabel(yLabToPlot[i])
        plt.legend()
        plt.grid()
        
        
# Plot MF-only values against RUN_VAR
varsToPlot = ['qb', 'qs_dint', 'qsus_tot_dint', 'qtot']
titleToPlot = ['Bed load transport', 'Susp.l.trsp. excl wave asym.', 'Total susp.l.trsp. incl wave asym.', 'Total transport']
yLabToPlot = ['$q_b$ [kg/m/s]', '$q_s$ [kg/m/s]', '$q_stot$ [kg/m/s]', '$q_tot$ [kg/m/s]']

if NS >1:
    for i, var in enumerate(varsToPlot):
        plt.figure()
        plt.title(f'{titleToPlot[i]} (sweep {RUN_VAR})')
        for ised in range(NS):
            plt.plot(run_values, single_values[(var+f'_frac_{ised+1}', 'Python')], color='r', linestyle=linestyles[ised], label=f'Python {int(DSI[ised]*1e6)} mu')
            try: # no qs without wave asym from TR2004
                plt.plot(run_values, single_values[(var+f'_frac_{ised+1}', 'TR2004')], color='b', linestyle=linestyles[ised], label=f'Fortran {int(DSI[ised]*1e6)} mu')
            except: continue
        plt.xlabel(x_label)
        plt.ylabel(yLabToPlot[i])
        plt.legend()
        plt.grid()
        
        
# Plot profiles for the first, middle, and last RUN_VAR
# Concentration is total concentration, not per fraction
varsToPlot = ['csand', 'UCz', 'UWz']
titleToPlot = ['Suspended sediment concentration', 'Velocity profile (current)', 'Velocity profile (wave/undertow)']
xLabToPlot = ['SSC [kg/m3]', 'UCz [m/s]', 'UWz [m/s]']
for i, var in enumerate(varsToPlot):
    midIdx = int(np.ceil(len(profiles)/4))
    lastIdx = len(profiles)-1
    plt.figure()
    plt.title(f'{titleToPlot[i]}')
    # First
    plt.plot(profiles['0']['Python'][var], profiles['0']['Python']['z'], 'r', label=f'P {RUN_VAR}={run_values[0]:.2f}')
    plt.plot(profiles['0']['TR2004'][var], profiles['0']['TR2004']['z'], 'b--', label=f'F {RUN_VAR}={run_values[0]:.2f}')
    # Middle
    plt.plot(profiles[str(midIdx)]['Python'][var], profiles[str(midIdx)]['Python']['z'], 'r', label=f'P {RUN_VAR}={run_values[midIdx]:.2f}')
    plt.plot(profiles[str(midIdx)]['TR2004'][var], profiles[str(midIdx)]['TR2004']['z'], 'b-.', label=f'F {RUN_VAR}={run_values[midIdx]:.2f}')
    # Last
    plt.plot(profiles[str(lastIdx)]['Python'][var], profiles[str(lastIdx)]['Python']['z'], 'r', label=f'P {RUN_VAR}={run_values[lastIdx]:.2f}')
    plt.plot(profiles[str(lastIdx)]['TR2004'][var], profiles[str(lastIdx)]['TR2004']['z'], 'b:', label=f'F {RUN_VAR}={run_values[lastIdx]:.2f}')
    
    plt.ylabel('depth [m]')
    plt.xlabel(xLabToPlot[i])
    plt.legend()
    plt.grid()
