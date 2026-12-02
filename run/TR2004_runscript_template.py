# -*- coding: utf-8 -*-
"""
Created on Wed May 14 13:38:25 2025

@author: Thomas Veerman
"""

# Basic script to run the model and get some outputs visualized
# Can be used as a starting point to write a runscript
# Plotting is set up for multiple sediment fractions

import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.append('..')
from main.TR2004 import TR2004

def angle_to_north(Ur, Vr):
	angle_rad = np.arctan2(Ur, Vr)
	angle_deg = np.degrees(angle_rad)
	return (angle_deg + 360) % 360

#%%
# Constants and initialization
g = 9.81

Times = np.arange(0, 2, 300/(24*3600))          # Time in days, 5 min steps
T = 12.25 / 24                                  # Tidal period in days
z0 = -1                                         # Bed level
wl = 1.5 * np.sin(2 * np.pi * Times / T)        # Water level as tidal signal
d = -z0 + wl                                    # Water depth
d[d<=0.05] = np.nan                             # Less than 5 cm depth = dry bed, no flow or transport
# If depth threshold is set to zero, transport just before and after wetting/drying explodes

# Sediment properties
NS=5
DSI = [50e-6, 70e-6, 150e-6, 200e-6, 300e-6]
PSI = [0.2, 0.2, 0.2, 0.2, 0.2]
D50 = DSI[2]
D10 = 40e-6
D90 = 250e-6
rhos = 2650 # density of sediment
psand, pmud, pgravel, pclay = 1, 0, 0, 0

# Water properties
te = 15     # temperature
sal = 25    # salinity

# Depth-averaged flow velocity timeseries
flow_velocity = 0.2 * np.cos(2 * np.pi * Times / T + 0.25*np.pi) 
Vr = flow_velocity * np.sin(np.radians(45)) # Flow in y-direction as tidal signal
Ur = flow_velocity * np.sin(np.radians(45)) # Flow in x-direction as tidal signal

# Wave property timeseries
Hs = np.ones_like(Times) * 0.2        # Significant wave height
Tp = np.ones_like(Times) * 5          # Peak period
phi = 0                               # Wave-current angle

# Vertical discretization
nrofsigmalevels = 50
iz = np.arange(1, nrofsigmalevels + 1)                  # Sigma level indices
salt = sal*np.ones((len(Times), nrofsigmalevels))       # salinity timeseries with vertical, assuming sal is a constant value

data = TR2004(
			Times=Times,
			Hs=np.ones_like(Vr)*Hs,
			Tp=np.ones_like(Vr)*Tp,
			Vr=Vr,
			Ur=Ur,
			Hdirto=((angle_to_north(Ur, Vr)-phi)%360)*np.ones_like(Vr), # wave direction in nautical convention
			Undertow=np.zeros_like(Vr),
			d=np.ones_like(Vr)*d,
			salt=salt,
			nfracs=NS,
            D10=D10,
            D50=D50,
            D90=D90,
			DSI=DSI,    
			pfracs=PSI,
			pclay=pclay,
			compute_undertow=False,
			keepwavesignal=True,
			nrofsigmalevels=nrofsigmalevels,
			iz=np.arange(1, nrofsigmalevels+1),
			Shields_Soulsby=False,
			wss_method='VanRijn'
)


#%%
# PLOTTING
plt.close('all')

# Timestep for profile plots
timestep = 150

#=== Timeseries plots ===#

# velocity over time
plt.figure()
plt.title('Current velocity')
plt.plot(Times, Vr, label='Vr')
plt.plot(Times, Ur, label='Ur')
plt.xlabel('Time (days)')
plt.ylabel('Current velocity (m/s)')
plt.grid()
plt.legend()

# depth over time
plt.figure()
plt.title('Depth and water level')
plt.plot(Times, d, label='d ')
plt.plot(Times, wl, label='wl')
plt.hlines(z0, Times[0], Times[-1], 'r', label='z0')
plt.xlabel('Time (days)')
plt.ylabel('Depth/wl (m/s)')
plt.grid()
plt.legend()

# transport over time - total over fractions
plt.figure()
plt.title('Sediment transport')
plt.plot(Times, data['qsx_dint'], label='qsx')
plt.plot(Times, data['qsy_dint'], label='qsy')
plt.plot(Times, data['qbx'], label='qbx')
plt.plot(Times, data['qby'], label='qby')
plt.xlabel('Time (days)')
plt.ylabel('Sediment transport - depth-integrated (kg/m2/s)')
plt.grid()
plt.legend()

# transport over time - per fraction
plt.figure()
plt.title('Sediment transport')
for frac in range(NS):
    plt.plot(Times, data['qsx_dint_frac'][frac,:], label=f'qsx {frac+1}')
    plt.plot(Times, data['qsy_dint_frac'][frac,:], label=f'qsy {frac+1}')
    plt.plot(Times, data['qbx_frac'][frac,:], label=f'qbx {frac+1}')
    plt.plot(Times, data['qby_frac'][frac,:], label=f'qby {frac+1}')
plt.xlabel('Time (days)')
plt.ylabel('Sediment transport - depth-integrated (kg/m2/s)')
plt.grid()
plt.legend()

# concentration over time
plt.figure()
plt.title('Near-bed suspended sediment concentration')
for frac in range(NS):
   plt.plot(Times, data['csandref'][frac,:], label=f'CA frac {frac+1}')
plt.xlabel('Time (days)')
plt.ylabel('Sediment concentration (kg/m3)')
plt.grid()
plt.legend()

# bottom stress over time
plt.figure()
plt.title('Bottom stress')
# plt.plot(Times, data['tauCEF'], label='τc_eff')
# plt.plot(Times, data['tauCWE'], label='τcw_eff')
plt.plot(Times, data['tauc'], label='τc')
plt.plot(Times, data['tauw'], label='τw')
plt.plot(Times, data['taucr'], 'k--', label='τcrit')
plt.xlabel('Time (days)')
plt.ylabel('Bottom stress (N/m2)')
plt.grid()
plt.legend()

# boundary layer thickness
plt.figure()
plt.title('Boundary layer thickness')
plt.plot(Times, data['aR'], label='aR')
plt.plot(Times, data['DELm'], label='DELm')
plt.plot(Times, data['DELw'], label='DELw')
plt.plot(Times, data['DS'], label='DS')
plt.xlabel('Time (days)')
plt.ylabel('Height above bed (m)')
plt.grid()
plt.legend()

# roughness heigth
plt.figure()
plt.title('Roughness height')
plt.plot(Times, data['RA'], label='RA')
plt.plot(Times, data['RC'], label='RC')
plt.plot(Times, data['RW'], label='RW')
plt.plot(Times, data['RCr'], label='RCr')
plt.plot(Times, data['RCmr'], label='RCmr')
plt.plot(Times, data['RWr'], label='RWr')
plt.xlabel('Time (days)')
plt.ylabel('Height above bed (m)')
plt.grid()
plt.legend()

#=== Profile plots ===#

# mixing
plt.figure()
plt.title(f'Mixing profiles at timestep {timestep}')
for frac in range(NS):
   plt.plot(data['ESC'][frac, timestep,:], data['z'][timestep,:], label=f'ESC frac {frac+1}')
   plt.plot(data['ESW'][frac, timestep,:], data['z'][timestep,:], label=f'ESW frac {frac+1}')
   plt.plot(data['ES'][frac, timestep,:], data['z'][timestep,:], label=f'ES frac {frac+1}')
plt.xlabel('Mixing coefficient (m2/s)')
plt.ylabel('Height above bed (m)')
plt.grid()
plt.legend()

# concentration profile
plt.figure()
plt.title(f'Concentration profile at timestep {timestep}')
for frac in range(NS):
   plt.plot(data['csand_frac'][frac, timestep,:], data['z'][timestep,:], label=f'cprof frac {frac+1}')
plt.xlabel('sediment concentration (kg/m3)')
plt.ylabel('Height above bed (m)')
plt.grid()
plt.legend()