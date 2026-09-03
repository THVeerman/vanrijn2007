# -*- coding: utf-8 -*-
"""
Created on Tue Jul  1 12:57:07 2025

@author: Thomas Veerman
"""

import numpy as np
import math

def calc_sedfracs(dsi, psi, pclay, ns, d10=None, d50=None, d90=None):
    """
    Parameters:
       dsi   : list or array of size fractions (particle diameters in meters)
       psi   : list or array of associated volume/mass fractions
       pclay : clay fraction (separate from psi)
       ns    : number of size classes (excluding clay)
       d10  : optional externally provided bulk d10 (10th percentile by mass)
       d50  : optional externally provided bulk d50 (median by mass)
       d90  : optional externally provided bulk d90 (90th percentile by mass)

    Returns:
       d10, d50, d90 : characteristic bulk particle diameters
       egfi          : list of hiding/exposure factors (Egiazaroff 1965 in Van Rijn 2007 Part III)
       
    Notes:
        Van Rijn 2007 Part III: "The MF method should be used for d90/ d10 4; about six to eight fractions should be used more 
        fractions for low velocity cases close to initiation of motion when part of the sediment may be immobile ; 
        the partitioning scheme fraction sizes should be based on the available sieve curve and on sensitivity computations 
        to obtain the proper converged transport rate ."
       
        TR2004.FOR uses an interpolation method to obtain d10, d50, and d90 in subroutine calc. 
        
        Such an approach is more suitable when you have access to full sieve curves which can be discretized into many fractions.
        
        The MF approach implemented in TR2004 is most suited to graded sand-gravel bed rivers. It is not suited to represent a separate sand and mud fraction.
        
        In case a full sieve curve is not available, we included an option to input values for bulk d10, d50, and d90 directly from (field) data,
        by specifying them as input for in this function. The option to use the original method is preserved if a user only specifies dsi and not d10, d50, and d90.
        
        If you want to model only a few fractions and do not have access to sieve curves or data to set d10 and d90, you must fall back on some rule of thumb such as d90 = 1.5 * d50.
       
        d10, d50, and d90 are BULK parameters of the entire mixture, not per-fraction.
        If bulk values are provided (from measurements), they are used as-is.
        Otherwise, they are computed from the discrete distribution (dsi, psi) following TR2004.FOR subroutine CALC:
        - d50: linear interpolation where cumulative psi crosses 0.5
        - d90: if cumulative psi at largest class < 0.9, set d90 = 1.5 * largest dsi; else interpolate at 0.9
        - d10: if first cumulative psi > 0.1, d10 = dclay + 0.1/hulp1 * (dsi1 - dclay); else interpolate at 0.1; clamp to dclay
        
    Special handling based on number of fractions:
       - If ns == 1: bulk d10, d50, d90 MUST be provided; this function returns EGFI=[1.0].
       - If ns > 1: dsi and psi must be provided. Provide either ALL of d10/d50/d90 (they will be used) or NONE (they will be computed as outlined).
    """
    
    dclay = 0.000008  # 8 micron threshold (m)  -> Van Rijn sets dclay higher than some others  

    # Special case: single fraction requires externally provided bulk D-values
    if ns == 1:
        if d10 is None or d50 is None or d90 is None:
            raise ValueError("For ns==1, bulk d10, d50, and d90 must be provided.")
        # EGFI is 1.0 for the single representative fraction
        return d10, d50, d90, [1.0]

    # Validate all-or-none for ns > 1
    all_given = (d10 is not None) and (d50 is not None) and (d90 is not None)
    none_given = (d10 is None) and (d50 is None) and (d90 is None)
    if ns > 1 and not (all_given or none_given):
        raise ValueError("Provide either all or none of d10, d50, and d90 when ns > 1.")

    # Convert to NumPy arrays for ns > 1
    dsi = np.array(dsi[:ns], dtype=float)
    psi = np.array(psi[:ns], dtype=float)
    hulp = np.zeros(ns)
    egfi = np.zeros(ns)

    # Mean diameter (dm) and cumulative volume fraction (hulp)
    # dm = np.sum(dsi * psi) # mean particle size, not used further so disabled
    for i in range(ns):
        hulp[i] = np.sum(psi[:i + 1])
        

    # Check mass balance for ns > 1
    if abs(hulp[-1] + pclay - 1.0) > 1e-3:
        raise ValueError("Sum of psi and pclay is not equal to 1.")
    
    """
    The hulp parameter represents a cumulative distribution over the fractions.
    This is used to assign a value to d10, d50, and d90. This only works with
    sufficient resolution, i.e. a lot of fractions.
    """

    # d50 calculation (if not provided): interpolate at 0.5
    if d50 is None:
        idx = None
        for i in range(ns - 1):
            if hulp[i] <= 0.5 <= hulp[i + 1]:
                idx = i
                break
        if idx is None:
            raise ValueError("d50 not found from distribution; provide bulk d50 or refine fractions.")
        d50 = dsi[idx] + (0.5 - hulp[idx]) / (hulp[idx + 1] - hulp[idx]) * (dsi[idx + 1] - dsi[idx])

    # d10 calculation (if not provided): TR2004 rule using dclay and interpolation at 0.1
    if d10 is None:
        if hulp[0] > 0.1:
            # smallest particle size is set to >= dclay
            d10 = dclay + 0.1 / hulp[0] * (dsi[0] - dclay)
        else:
            d10_found = None
            for i in range(ns - 1):
                if hulp[i] <= 0.1 <= hulp[i + 1]:
                    d10_found = dsi[i] + (0.1 - hulp[i]) / (hulp[i + 1] - hulp[i]) * (dsi[i + 1] - dsi[i])
                    break
            if d10_found is None:
                # If not found (e.g., ns==1 and hulp[0] <= 0.1), fall back to dclay
                d10 = dclay
            else:
                d10 = d10_found
        if d10 <= dclay:
            d10 = dclay

    # d90 calculation (if not provided): interpolate at 0.9, or rule of thumb if tail mass < 0.9
    if d90 is None:
        if hulp[-1] < 0.9:
            d90 = 1.5 * dsi[-1]
        else:
            d90_found = None
            for i in range(ns - 1):
                if hulp[i] <= 0.9 <= hulp[i + 1]:
                    d90_found = dsi[i] + (0.9 - hulp[i]) / (hulp[i + 1] - hulp[i]) * (dsi[i + 1] - dsi[i])
                    break
            if d90_found is None:
                raise ValueError("d90 not found from distribution; provide bulk d90 or refine fractions.")
            d90 = d90_found

    # EGFI calculation
    al19 = math.log(19.0)
    for i in range(ns):
        egfi[i] = (al19 / (al19 + math.log(dsi[i] / d50))) ** 2 # Egiazaroff 1965 in Van Rijn 2007 Part III

    return d10, d50, d90, egfi


#%%
# Example
if __name__ == "__main__":
    # Example data for 5 sediment fractions

    ns = 5
    
    # Representative median grain size per fraction (dsi)
    dsi = [10e-6, 30e-6, 60e-6, 150e-6, 700e-6]  # in meters
    
    # Corresponding mass fractions (psi) for each fraction
    psi = [0.1, 0.15, 0.25, 0.3, 0.2]  # sums to 1 - pclay (assuming pclay=0 here for simplicity)
    
    pclay = 0.0  # no clay fraction
    
    # Call without bulk d10, d50, d90 — they will be computed from the distribution
    d10a, d50a, d90a, egfi_a = calc_sedfracs(dsi, psi, pclay, ns)
    
    print("Without bulk D inputs:")
    print(f"d10 = {d10a*1e6:.2f} µm, d50 = {d50a*1e6:.2f} µm, d90 = {d90a*1e6:.2f} µm")
    
    # Call with bulk d10, d50 and d90 provided (e.g., measured)
    d10_meas = 20e-6
    d50_meas = 150e-6
    d90_meas = 400e-6
    d10b, d50b, d90b, egfi_b = calc_sedfracs(dsi, psi, pclay, ns, d10=d10_meas, d50=d50_meas, d90=d90_meas)
    
    print("\nWith bulk D inputs:")
    print(f"d10 = {d10b*1e6:.2f} µm, d50 = {d50b*1e6:.2f} µm, d90 = {d90b*1e6:.2f} µm")



