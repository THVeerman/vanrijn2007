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
        fcoarse : relative grain size factor to gravel -> (0.25 * dgravel / D50)**1.5
        fch2 : relative grain size to sand -> D50 / (1.5 * dsand)
        D50 : median grain size (m) - scalar or array over time
        D90 : 90th percentile grain size (m) - scalar or array over time
        d : water depth
        dsilt : transition diameter fine silt to coarse silt
        dsand : transition diameter coarse silt to sand
    """

    # Cast and broadcast all inputs to one common time shape (D50/D90 may vary over time)
    RMob, fcoarse, fch2, D50, D90, d, Hs = np.broadcast_arrays(
        np.atleast_1d(np.asarray(RMob, dtype=float)),
        np.atleast_1d(np.asarray(fcoarse, dtype=float)),
        np.atleast_1d(np.asarray(fch2, dtype=float)),
        np.atleast_1d(np.asarray(D50, dtype=float)),
        np.atleast_1d(np.asarray(D90, dtype=float)),
        np.atleast_1d(np.asarray(d, dtype=float)),
        np.atleast_1d(np.asarray(Hs, dtype=float)),
    )

    #------------------------------------------------------------------------#
    # Current- and wave-related roughness due to ripples share the same RMob-dependent formula
    i_ripple_lo = RMob <= 50
    i_ripple_mid = (RMob > 50) & (RMob <= 250)
    i_ripple_hi = RMob > 250

    ripple_formula = np.select(
        [i_ripple_lo, i_ripple_mid, i_ripple_hi],
        [150 * fcoarse * D50, (-0.65 * RMob + 182.5) * fcoarse * D50, 20 * fcoarse * D50],
        default=0.0,
    )

    # Current-related roughness due to ripples
    RCr = np.where(D50 <= dsilt, 20 * dsilt, ripple_formula)
    RCr = np.where(RCr <= D90, D90, RCr)
    RCr = np.minimum(RCr, 0.1)

    # Wave-related roughness due to ripples
    RWr = np.where(D50 <= dsilt, 20 * dsilt, ripple_formula)
    RWr = np.minimum(RWr, 0.1)

    # Current-related roughness due to megaripples
    i_50 = RMob <= 50
    i_50_550 = (RMob > 50) & (RMob <= 550)
    i_550 = RMob > 550

    # Megaripple roughness in three domains
    RCmr = np.select(
        [i_50, i_50_550, i_550],
        [0.0002 * fch2 * RMob * d, 
         fch2 * (-0.00002 * RMob + 0.011) * d, 
         np.zeros_like(RMob)],
        default=0.0,
    )
    RCmr = np.minimum(RCmr, 0.2)
    RCmr = np.where((RCmr < 0.02) & (D50 >= 1.5 * dsand), 0.02, RCmr)
    RCmr = np.where((RCmr < 0.02) & (D50 < 1.5 * dsand), 200 * (D50 / (1.5 * dsand)) * D50, RCmr)
    RCmr = np.where(D50 < 1.5 * dsand, 200 * (D50 / (1.5 * dsand)) * D50, RCmr)
    RCmr = np.where(D50 <= dsilt, 0.0, RCmr)

    # Current-related roughness due to dunes - only for rivers
    RCd = np.zeros_like(RMob)

    if rType == 'River':
        i_100 = (RMob <= 100) & (Hs <= 0.01)
        i_100_600 = (RMob > 100) & (RMob <= 600) & (Hs <= 0.01)
        i_600 = (RMob > 600) & (Hs <= 0.01)

        RCd = np.select(
            [i_100, i_100_600, i_600],
            [0.0004 * fch2 * RMob * d, fch2 * (-0.00008 * RMob + 0.048) * d, np.full_like(RMob, 0.02)],
            default=0.0,
        )

        # Lower limit based on grain size
        RCd = np.where(D50 < 1.5 * dsand, 200 * (D50 / (1.5 * dsand)) * D50, RCd)

        # No dunes if sediment is very fine
        RCd = np.where(D50 <= dsilt, 0.0, RCd)

        # Max roughness is 1 m
        RCd = np.minimum(RCd, 1.0)

    return RCr, RCmr, RCd, RWr

