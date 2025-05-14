# Author: Thomas Veerman
# Created: April 2025
# Description: function that computes the mixing coefficient profile for currents and waves in line with the TR2004 transport model (Van Rijn, 2007)

import numpy as np

def mixingCoeffs(DS, d, EBW, EMAXW, EMAXC, Z):
    """
    Inputs:
        DS:     Sediment mixing layer thickness (m)
        d:      Water depth (m)
        EBW:    Near-bed mixing coefficient for waves
        EMAXW:  Max mixing coefficient for waves
        EMAXC:  Max mixing coefficient for currents
        Z:      Vertical z-level profile of the velocity profile (m)
        
    Expected shape of inputs is (time,) except for Z which is (time,levels).
    
    Output:
        ESC:    Vertical mixing profile due to currents
        ESW:    Vertical mixing profile due to waves
        
    Output will have the same shape as Z
    
    Note on profiles: 
        The behavior of the waves profile includes a sediment mixing layer effect near the bottom,
        while the current-related profile only has the half depth condition. I find the condition
        that mixing maxes out at exactly half depth dubious, but this is how it is implemented in
        Van Rijn's TR2004 Fortran code.      

    """
    
    # Input validation
    if Z.ndim != 2:
        raise ValueError("Z must be a 2D array with shape (time, levels)")
    if not all(x.shape == DS.shape for x in [d, EBW, EMAXW, EMAXC]):
        raise ValueError("All 1D inputs must have the same shape as DS (i.e., (time,))")


    # Preallocate arrays for output
    ESW = np.full_like(Z, np.nan)  # (waves only)
    ESC = np.full_like(Z, np.nan)  # (currents only)

    # Expand dimensions to (time,1) for broadcasting
    DS_exp = DS[:, np.newaxis] 
    d_exp = d[:, np.newaxis]   
    EBW_exp = EBW[:, np.newaxis] 
    EMAXW_exp = EMAXW[:, np.newaxis] 
    EMAXC_exp = EMAXC[:, np.newaxis] 
    
    # Precompute reused expression for half depth
    halfDepth = 0.5 * d_exp

    # ---- WAVES (ESW) ----

    # Inside mixing layer
    ESW = np.where(Z <= DS_exp, EBW_exp, ESW)

    # Above mixing layer but below half depth
    condition_wave_mid = (Z > DS_exp) & (Z < halfDepth)
    ESW = np.where(
        condition_wave_mid,
        EBW_exp + (EMAXW_exp - EBW_exp) * ((Z - DS_exp) / (halfDepth - DS_exp)),
        ESW
    )

    # Above half depth
    ESW = np.where(Z >= halfDepth, EMAXW_exp, ESW)

    # ---- CURRENTS (ESC) ----

    # Below half depth
    ESC = np.where(
        Z < halfDepth,
        EMAXC_exp - EMAXC_exp * (1 - 2 * Z / d_exp) ** 2,
        ESC
    )

    # Above half depth
    ESC = np.where(Z >= halfDepth, EMAXC_exp, ESC)
    
    return ESC, ESW

