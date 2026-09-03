# -*- coding: utf-8 -*-
"""
Created on Thu Feb 19 12:26:09 2026

@author: Thomas Veerman, after Van Rijn (2007a) and TR2004.FOR
"""

import numpy as np

def bedformRoughness(RMob, fcoarse, fch2, D50, D90, d, Hs, rType, dsilt=np.array([0.000032]), dsand=np.array([0.000062])):
    
    """
    Input:
        RMob : mobility parameter
        fcoarse : 
        fch2
        D50 : median grain size
        D90 : 90th percentile grain size
        d : water depth
        dsilt : transition diameter fine silt to coarse silt
        dsand : transition diameter coarse silt to sand
    """
    
    #------------------------------------------------------------------------#    
    # Current-related roughness due to ripples
    RCr = np.zeros_like(RMob)
    i_50 = RMob <= 50
    i_50_250 = (RMob > 50) & (RMob <= 250)
    i_250 = RMob > 250
    
    RCr[i_50] = 150 * fcoarse * D50
    RCr[i_50_250] = (-0.65 * RMob[i_50_250] + 182.5) * fcoarse * D50
    RCr[i_250] = 20 * fcoarse * D50
    if D50 <= dsilt:
        RCr = 20 * dsilt * np.ones_like(RMob)
    RCr[RCr <= D90] = D90
    RCr[RCr >= 0.1] = 0.1
    
    # Current-related roughness due to megaripples
    RCmr = np.zeros_like(RMob)
    i_50 = RMob <= 50
    i_50_550 = (RMob > 50) & (RMob <= 550)
    i_550 = RMob > 550
    
    RCmr[i_50] = 0.0002 * fch2 * RMob[i_50] * d[i_50]
    RCmr[i_50_550] = fch2 * (-0.00002 * RMob[i_50_550] + 0.011) * d[i_50_550]
    RCmr[i_550] = 0.0
    RCmr[RCmr > 0.2] = 0.2
    RCmr[(RCmr < 0.02) & (D50 >= 1.5 * dsand)] = 0.02
    RCmr[(RCmr < 0.02) & (D50 < 1.5 * dsand)] = 200 * (D50 / (1.5 * dsand)) * D50
    if D50 < 1.5 * dsand:
        RCmr = 200 * (D50 / (1.5 * dsand)) * D50 * np.ones_like(RMob)
    if D50 <= dsilt:
        RCmr = np.zeros_like(RMob)
    
    # Current-related roughness due to dunes - only for rivers
    RCd = np.zeros_like(RMob)
    
    if rType == 'River':
        i_100 = (RMob <= 100) & (Hs <= 0.01)
        i_100_600 = (RMob > 100) & (RMob <= 600) & (d <= 0.01)
        i_600 = (RMob > 600) & (d <= 0.01)
    
        RCd[i_100] = 0.0004 * fch2 * RMob[i_100] * d[i_100]
        RCd[i_100_600] = fch2 * (-0.00008 * RMob[i_100_600] + 0.048) * d[i_100_600]
        RCd[i_600] = 0.02
        
        
        if D50 < 1.5 * dsand:
            RCd[:] = 200 * (D50/(1.5*dsand)) * D50
        
        # No dunes if sediment is very fine
        if D50 <= dsilt: 
            RCd[:] = 0
        
        RCd[RCd > 1.0] = 1.0

    
    # Wave-related roughness due to ripples
    RWr = np.zeros_like(RMob)
    RWr[i_50] = 150 * fcoarse * D50
    RWr[i_50_250] = (-0.65 * RMob[i_50_250] + 182.5) * fcoarse * D50
    RWr[i_250] = 20 * fcoarse * D50
    if D50 <= dsilt:
        RWr = 20 * dsilt * np.ones_like(RMob)
    RWr[RWr >= 0.1] = 0.1
    
    
    return RCr, RCmr, RCd, RWr

