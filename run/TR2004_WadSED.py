# -*- coding: utf-8 -*-
"""
Created on Wed Jan 14 15:17:09 2026

@author: 5728924
"""

import sys
sys.path.append('..')
from main.TR2004 import TR2004
import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import matplotlib.dates as mdates

def nan_blocks(x, tol=1):
    """
    Group data into blocks separated by >tol consecutive NaNs.

    Parameters
    ----------
    x : 1D array
        Input data with NaNs
    tol : int
        Maximum NaNs allowed within a block

    Returns
    -------
    block_id : array of int
        Block index per element, -1 for NaNs
    """
    isnan = np.isnan(x)

    # Count consecutive NaNs
    nan_run = np.zeros_like(x, dtype=int)
    for i in range(1, len(x)):
        nan_run[i] = nan_run[i-1] + 1 if isnan[i] else 0

    # NaNs that are long enough to break blocks
    separators = nan_run > tol

    # New block starts after a separator
    starts = np.zeros_like(x, dtype=int)
    starts[1:] = separators[:-1] & ~separators[1:]

    block_id = np.cumsum(starts)
    block_id[isnan] = -1

    return block_id
 
def nan_slope(x, dx=1.0):
    """
    Compute slope of 1D array with NaN blocks.
    Edge slopes of each block are extended inward.
    """
    x = np.asarray(x, float)
    slope = np.full_like(x, np.nan)

    valid = np.isfinite(x)
    idx = np.where(valid)[0]

    if len(idx) < 2:
        return slope

    # Find contiguous valid blocks
    splits = np.where(np.diff(idx) > 1)[0] + 1
    blocks = np.split(idx, splits)

    for b in blocks:
        if len(b) < 2:
            continue

        # interior (centered difference)
        slope[b[1:-1]] = (x[b[2:]] - x[b[:-2]]) / (2 * dx)

        # edges (forward / backward)
        slope[b[0]]  = (x[b[1]] - x[b[0]]) / dx
        slope[b[-1]] = (x[b[-1]] - x[b[-2]]) / dx

    return slope



#%%

station = 'B5'

grainsizes ={
   'B4': {'d10': 3.5e-6, 'd50': 41e-6, 'd90': 128e-6, 'plcay': 0.678},
   'B5': {'d10': 13e-6, 'd50': 110e-6, 'd90': 216e-6, 'plcay': 0.316},
   'B6': {'d10': 102e-6, 'd50': 162e-6, 'd90': 244e-6, 'plcay': 0.092},
   'B7': {'d10': 34e-6, 'd50': 137e-6, 'd90': 241e-6, 'plcay': 0.19}
   }

# Load field data
# dsvec = xr.open_dataset(fr"C:\Users\5728924\OneDrive - Universiteit Utrecht\Documents\0-Research\WadSED_Spring2025_v2\02_ProcessedData\{station}\ADV\Spring2025_ADV{station}_processed_v2.nc")
dsvec = xr.open_dataset(fr"C:\Users\5728924\OneDrive - Universiteit Utrecht\Documents\0-Research\WadSED_Spring2025_v2\03_TailoredData\{station}\ADV\Spring2025_ADV{station}_tailored_v2.nc")
# dsw = xr.open_dataset(fr"C:\Users\5728924\OneDrive - Universiteit Utrecht\Documents\0-Research\WadSED_Spring2025_v2\03_TailoredData\{station}\ADV\Spring2025_ADV{station}_waves_v2.nc")
dsaqd = xr.open_dataset(fr"C:\Users\5728924\OneDrive - Universiteit Utrecht\Documents\0-Research\WadSED_Spring2025_v2\03_TailoredData\{station}\AQD\Spring2025_AQD{station}_tailored_v2.nc")

# Ensure time domain matching
# dsw = dsw.reindex_like(dsvec)
dsaqd = dsaqd.reindex_like(dsvec)

# Load variables from data
t = dsvec.t
# Vr = dsvec.vlwfm.values
# Ur = dsvec.ulwfm.values
Vz = dsaqd.V.values
Uz = dsaqd.U.values
zvel=np.broadcast_to(dsaqd.zbins.values, Uz.shape) - dsaqd.zb.values
Vr = np.nanmean(dsaqd.V.values,axis=1)
Ur = np.nanmean(dsaqd.U.values, axis=1)
h = dsvec.eta.values + dsvec.zb.values
tw = dsvec.t
Hs = dsvec.Hm0.values
Tp = dsvec.Tps.values
Hdirto = dsvec.phi.values

# Sediment data from particle sizer
D10 = grainsizes[station]['d10']
D50 = grainsizes[station]['d50']
D90 = grainsizes[station]['d90']

pclay = 0 # set to value based on measurements? Has large effect on critical shear stress

# Estimation of other data
sal = 31
Temp = 5 # Celsius 

#%%
# plt.close('all')

fig, ax = plt.subplots(1, 1, figsize=(18,5))
ax.plot(t, Vr, label='Vr')
ax.plot(t, Ur, label='Ur')
ax.grid()
plt.legend()

fig, ax = plt.subplots(2, 1, figsize=(18,5))
ax[0].plot(tw, Hs, label='Hs')
ax[0].grid()
ax[1].plot(tw, Tp, label='Tp')
ax[1].grid()
fig.legend()


#%%
# =============================================================================
# Run TR2004
# =============================================================================

# Time array
Times = np.array(t - t[0]) / np.timedelta64(1, "D")

# Vertical discretization
nrofsigmalevels = 50
# salt = sal*np.ones((len(Times), nrofsigmalevels))       # salinity timeseries with vertica with a constant value
# salt = sal*np.ones((len(Times),))                       # salinity timeseries with a constant value

data = TR2004(
			Times=Times,
			Hs=Hs,
			Tp=Tp,
 			Vr=Vr,
 			Ur=Ur,
            # U1=Uz,
            # V1=Vz,
            # zvel=zvel,
			Hdirto=Hdirto,
			Undertow=np.zeros_like(Vr),
			d=h,
			salt=31,
            te=Temp,
			nfracs=1,
            D10=D10,
            D50=D50,
            D90=D90,
			pclay=pclay,
			compute_undertow=False,
			keepwavesignal=True,
            keepextensiveinput=True,
			nrofsigmalevels=nrofsigmalevels,
			iz=np.arange(1, nrofsigmalevels+1),
			Shields_Soulsby=False,
			wss_method='VanRijn',
            recomp_nearbot_velo = False,
            velo_prof_inp_rough = 0.0025,
)

#%%
# Plotting transport
# plt.close('all')

fig, ax = plt.subplots(3,1, figsize=(18,5))
ax[0].plot(t, data['qsx_dint'].T, 'r', linewidth=0.75, label='qsx')
ax[0].plot(t, data['qsy_dint'].T, 'b', linewidth=0.75, label='qsy')
ax[0].grid()
qbx = data['qbx'].T; qbx[qbx==0] = np.nan # bedload has zero when no transport -> set to nan for clarity
qby = data['qby'].T; qby[qby==0] = np.nan
ax[1].plot(t, qbx, 'r--', linewidth=0.75, label='qbx')
ax[1].plot(t, qby, 'b--', linewidth=0.75, label='qby')
ax[1].grid()
ax[2].plot(t, data['qs_asymx'].T, 'r-.', linewidth=0.75, label='qasymx')
ax[2].plot(t, data['qs_asymy'].T, 'b-.', linewidth=0.75, label='qasymy')
ax[2].grid()
ax[1].set_ylabel('transport [kg/m2/s')
fig.legend()

#%%
def quiver_timeline(ax, qy, qx, t_num, title, step=2, scale=3):
    y0 = np.zeros_like(qx)
    mag = abs(np.hypot(qx, qy))
    quiv = ax.quiver(
        t_num[::step], y0[::step],
        qx[::step], qy[::step],
        mag[::step], cmap='viridis',
        angles='uv',
        scale_units='width',
        scale=scale,
        width=0.001,
        clip_on=True
        # transform=ax.transData
    )
    ax.set_title(title)
    ax.set_yticklabels([])
    ax.grid()
    return quiv
 
# suspended load
fig, ax = plt.subplots(1, 1, figsize=(20, 4), sharex=True)
t_num = mdates.date2num(t)
quiv= quiver_timeline(ax, data['qsx_dint'].T, data['qsy_dint'].T, t_num, "qs (suspended load)", scale=30)
ax.xaxis_date()
cbar = fig.colorbar(quiv, ax=ax, pad=0.02)
cbar.set_label('|q| (transport magnitude)')

# ax.set_ylim(-0.2, 0.2)
# bedload (mask zeros)
# qbx = data['qbx']
# qby = data['qby']
# qbx[qbx == 0] = np.nan
# qby[qby == 0] = np.nan
# quiver_timeline(ax[1], qbx, qby, "qb (bedload)")
# # asymmetric transport
# quiver_timeline(ax[2], data['qs_asymx'], data['qs_asymy'], "qs asym")

#%%

hslope = nan_slope(h) # water level rate of change
v = np.nanpercentile(np.abs(hslope), 96)
norm = TwoSlopeNorm(vmin=-v, vcenter=0, vmax=v)

fig, ax = plt.subplots(1,1, figsize=(7,7))
sc = ax.scatter(data['qsx_dint'], data['qsy_dint'], c=hslope, cmap='Spectral_r', norm=norm, alpha=0.8)
plt.colorbar(sc, ax=ax, label='WL Change')
ax.quiver(np.nanmean(data['qsx_dint']), np.nanmean(data['qsy_dint']), color='k', alpha=0.8, label='tot. mean')
ax.set_aspect('equal')
# ax.set_xlim([-0.4,0.4])
# ax.set_ylim([-0.4,0.4])
ax.grid()


#%%
# Transport per tide
Qdict = {}
for q in ['qsx_dint', 'qsy_dint', 'qbx', 'qby', 'qs_asymx', 'qs_asymy']:
   block_id = nan_blocks(data[q].squeeze()) # find contiguous blocks of real data
   q_mean = []
   for i in np.unique(block_id):
      if i > 0:
         q_mean.append(np.mean(data[q].T[np.where(block_id==i)]))
   Qdict[q] = np.array(q_mean)
   
   
fig, ax = plt.subplots(1,1, figsize=(7,7))
fig.suptitle('Tidally averaged susp. transport')
ax.scatter(Qdict['qsx_dint'], Qdict['qsy_dint'], alpha=0.6, edgecolor='k', label='tide avg.')
ax.quiver(Qdict['qsx_dint'].mean(), Qdict['qsy_dint'].mean(), color='r', alpha=0.8, label='tot. mean')
ax.legend()
ax.set_aspect('equal')
# ax.set_xlim([-0.15,0.15])
# ax.set_ylim([-0.15,0.15])
ax.grid()
   
fig, ax = plt.subplots(1,1, figsize=(7,7))
fig.suptitle('Tidally averaged bedload transport')
ax.scatter(Qdict['qbx'], Qdict['qby'], alpha=0.6, edgecolor='k', label='tide avg.')
ax.quiver(Qdict['qbx'].mean(), Qdict['qby'].mean(), color='r', alpha=0.8, label='tot. mean')
ax.legend()
ax.set_aspect('equal')
# ax.set_xlim([-0.015,0.015])
# ax.set_ylim([-0.015,0.015])
ax.grid()