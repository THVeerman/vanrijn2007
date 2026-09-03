# -*- coding: utf-8 -*-
"""
Created on Thu Sep 18 11:39:05 2025

@author: Thomas Veerman

Description: Implementation of the Ruessink (2012) method for wave asymmetry into sediment transport,
following Boechat-Albernaz et al. (2022) https://doi.org/10.3390/jmse7060188

"""

import numpy as np

def WaveSignalRuessink(Uw, Hs, Tp, k, depth, nstepsintrawave=200):
   
   """
   Input:
      Uw (float or array):    Amplitude of orbital velocity (m/s)
      Hs (float or array):    Significant wave height (m)
      Tp (float or array):    Peak period (s)
      k (float or array):     Wave number (-)
      d (float or array):     Water depth (m)
      nstepsintrawave (int):  Number of steps to discretize the wave signal 
   
   Output:
      ut1 (array): timeseries of orbital velocity [ntime,] or [ntime, n_conditions]
   """
   
   # Convert inputs to arrays and ensure proper shape for broadcasting
   Uw = np.atleast_1d(Uw)
   Hs = np.atleast_1d(Hs)
   Tp = np.atleast_1d(Tp)
   k = np.atleast_1d(k)
   depth = np.atleast_1d(depth)
   
   # Fitted parameters 
   p1=0
   p2=0.857
   p3=-0.471
   p4=0.297
   p5=0.815
   p6=0.672

   nnn = np.arange(nstepsintrawave)       # Indices of timesteps
   dtt = Tp / (nstepsintrawave)       # Timestep length per condition
   wavetime = nnn[:, None] * dtt[None, :]        # Timesteps in seconds (nstepsintrawave, ntimes)

   # Angular frequency
   omega = 2 * np.pi / Tp # use Tp not regular wave period
   
   # Ursell number
   Ur = (3*Hs * k) / (8 * (k*depth)**3)
   
   # Non-linearity parameter
   B = p1 + (p2-p1) / (1 + np.exp( (p3-np.log(Ur)/p4) )) 
   
   # Non-linearity phase Ψ
   Psi = -90 + 90 * np.tanh(p5/Ur**p6)
   
   # Skewness and Asymmetry
   Sk = B * np.cos(np.radians(Psi))
   As = B * np.sin(np.radians(Psi))
   
   # New non-linearity parameter b and phase 𝜙
   b = np.sqrt(2*B**2)/np.sqrt(9 + 2*B**2)  # no sqrt in denominator is typo in paper: pers. comm. Marcio Boechat-Albernaz
   r = 2*b / (1+b**2)
   phi = -1 * np.arctan2(As, Sk) - np.pi/2 # As is numerator, Sk is denominator
   
   # Orbital velocity timeseries
   # non-dimensional factor that matches Uw and u amplitudes
   f = np.sqrt(1-r**2) 
   # wavetime modified to t1 to ensure u(0)=0
   # Add newaxis to ensure proper broadcasting for array inputs
   t1 = wavetime - (1 / omega) * np.arcsin(r * np.sin(phi) / (1 + f))
   # Orbital velocity timeseries
   term1 = np.sin(omega*t1) + r*np.sin(phi)/(1+f)
   term2 = 1 - r*np.cos(omega*t1 + phi)
   ut1 = Uw * f * term1 / term2
   
   # peak onshore/offshore velocities
   ubwfor = np.max(ut1, axis=0)
   ubwback = abs(np.min(ut1, axis=0))
 

   ut1 = ut1.T       # transpose so shape is (ntimes, nstepsintrawave)
   wavetime = wavetime.T
   
   return ut1, ubwfor, ubwback, Ur, Sk, As, wavetime


# Example
if __name__ in "__main__":
   import matplotlib.pyplot as plt
   import matplotlib.cm as cm
   plt.close('all')
   # Example 1
   Hs = np.arange(0.1,3.1,0.1)
   l=4
   L = np.ones_like(Hs) *l # m
   tp = 3
   Tp = np.ones_like(Hs) * tp # s
   k = np.ones_like(Hs) * 2*np.pi/L # wavenumber
   d = 0.5
   depth = np.ones_like(Hs) * 1 # depth, m
   Uw = np.pi * Hs / (Tp * np.sinh(k * depth))
   ut1, ubwfor, ubwback, Ur, Sk, As, wavetime = WaveSignalRuessink(Uw, Hs, Tp, k, depth, nstepsintrawave=200)
   
   
   plt.figure()
   plt.title(f'L={l}m, Tp={tp}s, d={d}m')
   # Create a color map from red to blue
   colors = cm.coolwarm(np.linspace(0, 1, len(Hs)))
   for i in range(len(Hs)):
      plt.plot(wavetime[i,:], ut1[i,:], color=colors[i], alpha=0.7)      
      # Show ubwfor and ubwback
      idxf = np.where(ut1[i,:]==np.max(ut1[i,:]))[0]
      plt.scatter(wavetime[i, idxf], ubwfor[i], color='g', edgecolor='k')   
      idxb = np.where(ut1[i,:]==np.min(ut1[i,:]))[0]
      plt.scatter(wavetime[i,idxb], -ubwback[i], color='g', edgecolor='k')   
   plt.xlabel('time [s]')
   plt.ylabel('near-bed orbital velocity [m/s]')
   plt.grid()
   
   # Add colorbar
   sm = cm.ScalarMappable(cmap=cm.coolwarm, norm=plt.Normalize(vmin=Hs.min(), vmax=Hs.max()))
   sm.set_array([])
   cbar = plt.colorbar(sm, ax=plt.gca())
   cbar.set_label('Hs (m)',rotation=90, labelpad=15)
   
   plt.figure()
   plt.title(f'L={l}m, Tp={tp}s, d={d}m')
   plt.plot(Hs, ubwfor, label='u_on')
   plt.plot(Hs, ubwback, label='|u_off|')
   plt.xlabel('Wave height [m]')
   plt.ylabel('peak on/off orbital velocity [m/s]')
   plt.legend()
   plt.grid()
   
   
   # Example 2
   Hs = np.arange(0.1,3.1,0.1)
   l=10
   L = np.ones_like(Hs) *l # m
   tp = 8
   Tp = np.ones_like(Hs) * tp # s
   k = np.ones_like(Hs) * 2*np.pi/L # wavenumber
   d = 5
   depth = np.ones_like(Hs) * 1 # depth, m
   Uw = np.pi * Hs / (Tp * np.sinh(k * depth))
   ut1, ubwfor, ubwback, Ur, Sk, As, wavetime = WaveSignalRuessink(Uw, Hs, Tp, k, depth, nstepsintrawave=200)
   
   
   plt.figure()
   plt.title(f'L={l}m, Tp={tp}s, d={d}m')
   # Create a color map from red to blue
   colors = cm.coolwarm(np.linspace(0, 1, len(Hs)))
   for i in range(len(Hs)):
      plt.plot(wavetime[i,:], ut1[i,:], color=colors[i], alpha=0.7)
      # Show ubwfor and ubwback
      idxf = np.where(ut1[i,:]==np.max(ut1[i,:]))[0]
      plt.scatter(wavetime[i, idxf], ubwfor[i], color='g', edgecolor='k')   
      idxb = np.where(ut1[i,:]==np.min(ut1[i,:]))[0]
      plt.scatter(wavetime[i,idxb], -ubwback[i], color='g', edgecolor='k')
   plt.xlabel('time [s]')
   plt.ylabel('near-bed orbital velocity [m/s]')
   plt.grid()
   
   # Add colorbar
   sm = cm.ScalarMappable(cmap=cm.coolwarm, norm=plt.Normalize(vmin=Hs.min(), vmax=Hs.max()))
   sm.set_array([])
   cbar = plt.colorbar(sm, ax=plt.gca())
   cbar.set_label('Hs (m)',rotation=90, labelpad=15)
   
   plt.figure()
   plt.title(f'L={l}m, Tp={tp}s, d={d}m')
   plt.plot(Hs, ubwfor, label='u_on')
   plt.plot(Hs, ubwback, label='|u_off|')
   plt.xlabel('Wave height [m]')
   plt.ylabel('peak on/off orbital velocity [m/s]')
   plt.legend()
   plt.grid()



