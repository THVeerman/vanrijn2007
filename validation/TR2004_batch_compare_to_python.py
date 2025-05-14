#%%
# AUTHOR: Thomas Veerman / Bart Grasmeijer
# CREATED: April 2025
# DESCRIPTION: This code runs specified input through the TR2004 model in Fortran. Based on MATLAB code by Bart Grasmeijer. Compares output to python version of TR2004 by Thomas Veerman for code validation.
# REQUIREMENTS: This code does not work without the required .dll files and the Fortran TR2004.exe file.

#%%
# Import packages
import sys
import os
import subprocess
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

# Import model function
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from main.TR2004_main import TR2004

#%% Custom functions
def findmatch(content, lineName):
    match = next((line for line in content if lineName in line), None)
    if match:
        numbers = re.findall(r'[-+]?[0-9]*\.?[0-9]+', match)
        if numbers:
            return float(numbers[0]) * 10**int(numbers[-1])
    return np.nan

def angle_to_north(Ur, Vr):
    angle_rad = np.arctan2(Ur, Vr)
    angle_deg = np.degrees(angle_rad)
    return (angle_deg + 360) % 360

#%% Initialize input
print('Preparing parameters...')
PHI = np.arange(0, 185, 5)  # PHI  = ANGLE CURRENT AND WAVES 0-360 [DEG]
VR = np.ones_like(PHI)*0.5 # Fortran Vr is at minimum abs(0.001)
UR = np.ones_like(VR) * 0   #-0.001 # UR   = MEAN VEL. IN WAVE DIR(-BACK) [M/S]
d = np.ones_like(VR) * 1 # HD   = WATER DEPTH [M]
Hs = np.ones_like(VR) * 0.03   # HS   = SIGNIFICANT WAVE HEIGHT [M]
TP = np.ones_like(VR) * 5   # TP   = PEAK WAVE PERIOD [S]
NS = 1                      # NS = NUMBER OF SAND FRACTIONS
D10 = 100e-6                 # Diameter DSI [M], Fraction PSi; SUM PSi+PCLAY=1
D50 = 150e-6                # Diameter DSI [M], Fraction PSi; SUM PSi+PCLAY=1
D90 = 2.5*D50               # Diameter DSI [M], Fraction PSi; SUM PSi+PCLAY=1
PCLAY = 0       # PCLAY = FRACTION OF CLAY (0-8 mu) IN BED
RTYPE = 3       # TYPE OF ROUGHNESS (RIVER=1; ESTUARY=2; SEA=3)
FCR = 1.0       # FCR = CORR.FACTOR CRIT. BED SH. ST. [default=1]
TE = 15.0       # TE   = WATER TEMPERATURE [CELSIUS]
SA = 30         # SA   = SALINITY OF FLUID [PROMILLE]
rhos = 2650

# Create storage DataFrame
data_columns = ['Qb', 'Qs', 'Qstot', 'Qsasym', 'Qtot',
                'L', 'UBWr', 'EBW', 'BLL_curr', 'CA']
columns = pd.MultiIndex.from_product([['TR2004', 'Python'], data_columns], names=['model', 'parameter'])
results = pd.DataFrame(index=PHI, columns=columns, dtype=float)

#%% Run model
for i, phi in enumerate(PHI):
    print(f'Iteration {i+1}/{len(PHI)}: PHI={phi}')
    # Prepare Fortran input file
    TR2004input = f"""{d[i]:.2f}        HD   = WATER DEPTH [ M ]
{VR[i]:.2f}        VR   = MEAN VEL. IN CURRENT DIR. [ M/S ]
{UR[i]:.2f}        UR   = MEAN VEL. IN WAVE DIR(-BACK) [ M/S ]
{Hs[i]:.2f}        HS   = SIGNIFICANT WAVE HEIGHT [ M ]
{TP[i]:.2f}        TP   = PEAK WAVE PERIOD [ S ]
{phi:.2f}       PHI  = ANGLE CURRENT AND WAVES 0-360 [ DEG ]
{NS:.0f}           NS= NUMBER OF SAND FRACTIONS
{D10:.6f}    Diameter DSI [M],Fraction PSi;SUM PSi+PCLAY=1
{D50:.6f}    Diameter DSI [M],Fraction PSi;SUM PSi+PCLAY=1
{D90:.6f}    Diameter DSI [M],Fraction PSi;SUM PSi+PCLAY=1
{PCLAY:.2f}        PCLAY = FRACTION OF CLAY (0-8 mu)IN BED
{RTYPE:.0f}           TYPE OF  ROUGHNESS (RIVER=1; ESTUARY=2; SEA=3)
{FCR:.1f}         FCR= CORR.FACTOR CRIT. BED SH. ST.[default=1]
{TE:.1f}        TE   = WATER TEMPERATURE [ CELSIUS ]
{SA:.1f}         SA   = SALINITY OF FLUID [ PROMILLE ]"""
    with open('TR2004INPUT.TXT', 'w') as f:
        f.write(TR2004input)

    # Run Fortran
    subprocess.call('TR2004batch02.exe', shell=True)

    # Parse Fortran output
    with open('TR2004.OUT', 'r') as f:
        content = f.readlines()

    results.loc[phi, ('TR2004', 'Qb')] = findmatch(content, 'BED LOAD TRANSPORT VECTOR')
    results.loc[phi, ('TR2004', 'Qs')] = findmatch(content, 'SUSPENDED LOAD TRANSPORT VECTOR')
    results.loc[phi, ('TR2004', 'Qtot')] = findmatch(content, 'TOTAL LOAD TRANSPORT VECTOR')
    results.loc[phi, ('TR2004', 'Qsasym')] = findmatch(content, 'SUSP. L. TR. IN WAVE DIR due to asymm')
    results.loc[phi, ('TR2004', 'L')] = findmatch(content, ' L     = WAVE LENGTH')
    results.loc[phi, ('TR2004', 'UBWr')] = findmatch(content, 'UBWr   = Repr. PEAK ORBITAL VELOCITY')
    results.loc[phi, ('TR2004', 'BLL_curr')] = findmatch(content, 'VRa= VEL. AT EDGE BED LOAD LAYER')
    # try:
        
    profiles = pd.read_csv('TR2004.OUT', sep=r'\s+', skiprows=177, header=None)
    profiles.columns = ['HEIGHT Z','CONCENTRATION','VELOCITY CURR','TRANSPORT CURR','VELOCITY WAVE','TRANSPORT WAVE']
    results.loc[phi, ('TR2004', 'CA')] = profiles.loc[0, 'CONCENTRATION']
    results.loc[phi, ('TR2004', 'EBW')] = float(content[53][-11:-1])
    # except:
    #     pass

    # Run Python model
    Times = np.arange(0, 1, 1)
    nrofsigmalevels = 50
    Vr = np.ones_like(Times) * VR[i] * np.sin(np.radians(45))
    Ur = np.ones_like(Times) * VR[i] * np.sin(np.radians(45))
    salt = SA * np.ones((len(Times), nrofsigmalevels))

    data = TR2004(
        Times=Times,
        Hs=np.ones_like(Vr)*Hs[i],
        Tp=np.ones_like(Vr)*TP[i],
        Vr=Vr,
        Ur=Ur,
        Hdirto=((angle_to_north(Ur, Vr)-PHI[i])%360)*np.ones_like(Vr),
        Undertow=np.ones_like(Vr)*UR[i],
        d=np.ones_like(Vr)*d[i],
        salt=salt,
        D10=D10,
        D50=D50,
        D90=D90,
        pclay=PCLAY,
        computewaverelated=True,
        compute_stokes_return_flow=False,
        compute_undertow=False,
        keepwavesignal=True,
        nrofsigmalevels=nrofsigmalevels,
        iz = np.arange(1, nrofsigmalevels+1),
        Shields_Soulsby=False,
        wss_Soulsby=False
        )

    Qbx, Qby = data['qb_sandx'][0][0], data['qb_sandy'][0][0]
    Qscx, Qscy = data['qs_sandx_dint'][0][0], data['qs_sandy_dint'][0][0]
    Qasx, Qasy = data['qs_asymx'][0][0], data['qs_asymy'][0][0]

    results.loc[phi, ('Python', 'Qb')] = np.sqrt(Qbx**2 + Qby**2)
    results.loc[phi, ('Python', 'Qs')] = np.sqrt(Qscx**2 + Qscy**2)
    results.loc[phi, ('Python', 'Qsasym')] = data['qs_asym'][0][0]
    results.loc[phi, ('Python', 'Qstot')] = np.sqrt((Qscx + Qasx)**2 + (Qscy + Qasy)**2)
    results.loc[phi, ('Python', 'Qtot')] = np.sqrt(data['qtot_sandx'][0][0]**2 + data['qtot_sandy'][0][0]**2)
    results.loc[phi, ('Python', 'L')] = data['L'].item()
    results.loc[phi, ('Python', 'UBWr')] = data['UBWr'].item()
    results.loc[phi, ('Python', 'EBW')] = data['EBW'].item()
    results.loc[phi, ('Python', 'BLL_curr')] = data['UCaR'].item()
    results.loc[phi, ('Python', 'CA')] = data['CA'].item()

#%% Plotting

plt.close('all')

plt.figure()
plt.title(f'Bed load\n VR={VR[0]:.3f}m/s Undertow={UR[0]}m/s | Hs={Hs[0]}m | Tp={TP[0]}s | d={d[0]}m')
plt.plot(PHI, results[('TR2004', 'Qb')], 'b', label='TR2004')
plt.plot(PHI,  results[('Python', 'Qb')], 'r', label='Python')
diff = results[('TR2004', 'Qb')] -  results[('Python', 'Qb')]
plt.plot(PHI, diff, 'g', label='diff')
plt.xlabel('Wave-current angle [deg]')
plt.ylabel('Bed load transport [kg/m/s]')
plt.legend()
plt.grid()


plt.figure()
plt.title(f'Near-bed velocity at the edge of bnd lyr\n VR={VR[0]:.3f}m/s Undertow={UR[0]}m/s | Hs={Hs[0]}m | Tp={TP[0]}s | d={d[0]}m')
plt.plot(PHI, results[('TR2004', 'BLL_curr')], 'b', label='TR2004')
plt.plot(PHI,  results[('Python', 'BLL_curr')], 'r', label='Python')
plt.xlabel('Wave-current angle [deg]')
plt.ylabel('Velocity [m/s]')
plt.legend()
plt.grid()

plt.figure()
plt.title(f'Suspended load transport \n VR={VR[0]:.3f}m/s Undertow={UR[0]}m/s | Hs={Hs[0]}m | Tp={TP[0]}s | d={d[0]}m')
plt.plot(PHI, results[('TR2004', 'Qs')], 'b', label='TR2004 total Qs') 
plt.plot(PHI,  results[('Python', 'Qstot')], 'r', label='Python total Qs')
# plt.plot(PHI, Qs_Python, 'r', label='Python curr+und')
plt.plot(PHI,  results[('Python', 'Qstot')] -  results[('TR2004', 'Qs')], 'g', label='Python - Fortran')
plt.plot(PHI, results[('TR2004', 'Qsasym')], 'b-.', label='TR2004 asym')
plt.plot(PHI,  results[('Python', 'Qsasym')], 'r-.', label='Python asym')
plt.xlabel('Wave-current angle [deg]')
plt.ylabel('Suspended load load transport [kg/m/s]')
plt.legend()
plt.grid()

plt.figure()
plt.title(f'Total load\n VR={VR[0]:.3f}m/s Undertow={UR[0]}m/s | Hs={Hs[0]}m | Tp={TP[0]}s | d={d[0]}m')
plt.plot(PHI, results[('TR2004', 'Qtot')], 'b', label='TR2004') 
plt.plot(PHI,  results[('Python', 'Qtot')], 'r', label='Python')
plt.xlabel('Wave-current angle [deg]')
plt.ylabel('Total load load transport [kg/m/s]')
plt.legend()
plt.grid()

plt.figure()
plt.title(f'Wave length\n VR={VR[0]:.3f}m/s Undertow={UR[0]}m/s | Hs={Hs[0]}m | Tp={TP[0]}s | d={d[0]}m')
plt.plot(PHI, results[('TR2004', 'L')], 'b', label='TR2004')
plt.plot(PHI,  results[('Python', 'L')], 'r', label='Python')
plt.xlabel('Wave-current angle [deg]')
plt.ylabel('Wave length [m]')
plt.ylim([0,1.1*np.max( results[('Python', 'L')])])
plt.legend()
plt.grid()

plt.figure()
plt.title(f'Rep. Orbital Velocity\n VR={VR[0]:.3f}m/s Undertow={UR[0]}m/s | Hs={Hs[0]}m | Tp={TP[0]}s | d={d[0]}m')
plt.plot(PHI, results[('TR2004', 'UBWr')], 'b', label='TR2004')
plt.plot(PHI,  results[('Python', 'UBWr')], 'r', label='Python')
plt.xlabel('Wave-current angle [deg]')
plt.ylabel('UBWr [m/s]')
plt.legend()
plt.grid()

plt.figure()
plt.title(f'Near-bed Mixing Coeff (waves)\n VR={VR[0]:.3f}m/s Undertow={UR[0]}m/s | Hs={Hs[0]}m | Tp={TP[0]}s | d={d[0]}m')
plt.plot(PHI, results[('TR2004', 'EBW')], 'b', label='TR2004')
plt.plot(PHI,  results[('Python', 'EBW')], 'r', label='Python')
plt.xlabel('Wave-current angle [deg]')
plt.ylabel('EBW [m2/s]')
plt.legend()
plt.grid()

# Plot profile of last run 
plt.figure()
plt.title(f'Concentration profile\n VR={VR[0]:.3f}m/s | Undertow={UR[0]}m/s | Hs={Hs[0]}m | Tp={TP[0]}s | d={d[0]}m | phi={PHI[i]}deg')
plt.plot(profiles['CONCENTRATION'], profiles['HEIGHT Z'], 'b', label='TR2004')
plt.plot(data['csand'][0,:], data['z'][0,:], 'r', label='Python')
# Add gradients to the plot
gradP = np.diff(data['csand'][0,:])
gradF = np.diff(profiles['CONCENTRATION'])
plt.plot(gradF, profiles['HEIGHT Z'][1:], 'b', linewidth=1, label='dcdz F')
plt.plot(gradP, data['z'][0,1:], 'r', linewidth=1, label='dcdz P')
# plt.plot(data['ctest D3D'][0,:]*2650, data['ztest D3D'][0,:], label='D3D test')
plt.xlabel('Concentration [kg/m3]')
plt.ylabel('Height above bed [m]')
plt.legend()
plt.grid()

plt.figure()
plt.title(f'Velocity profile\n VR={VR[0]:.3f}m/s | Undertow={UR[0]}m/s | Hs={Hs[0]}m | Tp={TP[0]}s | d={d[0]}m | phi={PHI[i]}deg')
plt.plot(profiles['VELOCITY CURR'], profiles['HEIGHT Z'], 'b', label='TR2004')
UzVz = np.sqrt(data['V1'][0,:]**2 + data['U1'][0,:]**2)
plt.plot(UzVz, data['z'][0,:], 'r', label='Python')
plt.xlabel('Velocity [m/s]')
plt.ylabel('Height above bed [m]')
plt.legend()
plt.grid()


plt.figure()
plt.title(f'Velocity profile wave\n VR={VR[0]:.3f}m/s | Undertow={UR[0]}m/s | Hs={Hs[0]}m | Tp={TP[0]}s | d={d[0]}m | phi={PHI[i]}deg')
plt.plot(profiles['VELOCITY WAVE'], profiles['HEIGHT Z'], 'b', label='TR2004')
UwzVwz = -1*np.sqrt(data['Vw1'][0,:]**2 + data['Uw1'][0,:]**2)
plt.plot(UwzVwz, data['z'][0,:], 'r', label='Python')
plt.xlabel('Velocity [m/s]')
plt.ylabel('Height above bed [m]')
plt.legend()
plt.grid()

plt.figure()
plt.title(f'Reference concentration CA\n VR={VR[0]:.3f}m/s | Undertow={UR[0]}m/s | Hs={Hs[0]}m | Tp={TP[0]}s | d={d[0]}m')
plt.plot(PHI, results[('TR2004', 'CA')], 'b', label='TR2004')
plt.plot(PHI,  results[('Python', 'CA')]*2650, 'r', label='Python')
plt.xlabel('Wave-current angle [deg]')
plt.ylabel('Concentration [kg/m3]')
plt.legend()
plt.grid()


plt.figure()
plt.title(f'Total velprof in curr dir\n VR={VR[0]:.3f}m/s | Undertow={UR[0]}m/s | Hs={Hs[0]}m | Tp={TP[0]}s | d={d[0]}m | phi={PHI[i]}deg')
velprofTR2004 = profiles['VELOCITY WAVE']*np.cos(np.radians(PHI[-1])) + profiles['VELOCITY CURR']
plt.plot(velprofTR2004, profiles['HEIGHT Z'], 'b', label='TR2004')
velprofPython = data['UWz'] * np.cos(np.radians(PHI[-1])) + UzVz
plt.plot(velprofPython.T, data['z'][0,:], 'r', label='Python')
plt.xlabel('Velocity [m/s]')
plt.ylabel('Height above bed [m]')
plt.legend()
plt.grid()