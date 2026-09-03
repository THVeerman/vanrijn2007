# -*- coding: utf-8 -*-
"""
Created on Fri Oct 10 14:29:32 2025

@author: Thomas Veerman
"""

import numpy as np

# --- Helper to summarize indices ---
def _summarize(idx, label, max_warn, n):
    n_issues = len(idx)
    if n_issues == 0:
        return None
    if n_issues > max_warn:
        return f"{label}: unrealistic in {n_issues} of {n} timesteps."
    else:
        idx_str = ", ".join(map(str, idx))
        return f"{label} at timesteps [{idx_str}]."

def check_wave_realism(Hs, L, k, T, h, g=9.81, tol=0.15, max_warn=10):
    """
    Check physical realism of time-varying wave parameters, allowing zeros for dry or blocked cases.

    Parameters
    ----------
    Hs, L, k, T, h : array_like
        Arrays of wave parameters (must be broadcastable to same shape).
        Zeros are treated as 'no wave' or 'dry' conditions and skipped in checks.
    g : float, optional
        Gravitational acceleration [m/s^2]
    tol : float, optional
        Relative tolerance for dispersion/k-L consistency (default = 15%)
    max_warn : int, optional
        Maximum number of timestep indices shown before summarizing (default = 10)

    Returns
    -------
    warnings : dict
        Dictionary of warnings, one entry per type of physical check.
    """

    # Ensure numpy arrays
    Hs = np.atleast_1d(Hs).astype(float)
    L  = np.atleast_1d(L).astype(float)
    k  = np.atleast_1d(k).astype(float)
    T  = np.atleast_1d(T).astype(float)
    h  = np.atleast_1d(h).astype(float)

    n = Hs.size
    warnings = {}

    # --- Identify valid timesteps (wave present) ---
    # Zeros mean dry or no-solution due to waves not propagating against strong current -> don't need to be checked
    valid_mask = (Hs > 0) & (L > 0) & (k > 0) & (T > 0) & (h > 0)
    invalid_mask = (Hs < 0) | (L < 0) | (k < 0) | (T < 0) | (h < 0)

    # --- Initialize all checks as False ---
    breaking = np.zeros_like(Hs, dtype=bool)
    steep = np.zeros_like(Hs, dtype=bool)
    kL_mismatch = np.zeros_like(Hs, dtype=bool)
    disp_mismatch = np.zeros_like(Hs, dtype=bool)

    # --- Perform checks only on valid timesteps ---
    if np.any(valid_mask):
        Hv, Lv, kv, Tv, hv = Hs[valid_mask], L[valid_mask], k[valid_mask], T[valid_mask], h[valid_mask]

        # Breaking criterion
        breaking[valid_mask] = Hv / hv > 0.78

        # Wave steepness
        steep[valid_mask] = Hv / Lv > 0.142

        # k-L relation
        kL_mismatch[valid_mask] = np.abs(kv * Lv - 2 * np.pi) / (2 * np.pi) > tol

        # Dispersion relation
        L_disp = (g * Tv**2) / (2 * np.pi) * np.tanh(kv * hv)
        disp_mismatch[valid_mask] = np.abs(L_disp - Lv) / Lv > tol

    # --- Compile results ---
    issues = {
        "Negative parameter values": np.where(invalid_mask)[0],
        "Breaking limit exceeded (Hs/h > 0.78)": np.where(breaking)[0],
        "Wave steepness too high (Hs/L > 0.142)": np.where(steep)[0],
        "Inconsistent k–L relation": np.where(kL_mismatch)[0],
        "Dispersion relation mismatch": np.where(disp_mismatch)[0],
    }

    for name, idx in issues.items():
        msg = _summarize(idx, name, max_warn, n)
        if msg:
            warnings[name] = msg

    if not warnings:
        warnings["OK"] = "All wave parameters are physically consistent (or zero)."

    return warnings


def enforce_wave_realism(Hs, L, k, T, h, g=9.81, tol=0.15):
    """
    Enforce physical realism by zeroing unrealistic wave heights.

    Parameters
    ----------
    Hs, L, k, T, h : array_like
        Arrays of wave parameters (must be broadcastable to same shape).
        Zeros in L, k, T, or h are interpreted as 'no wave' or 'dry' conditions.
    g : float, optional
        Gravitational acceleration [m/s^2]
    tol : float, optional
        Relative tolerance for dispersion/k-L consistency (default = 15%)

    Returns
    -------
    Hs_corrected : ndarray
        Copy of Hs with unrealistic values set to 0.
    mask_unrealistic : ndarray of bool
        Boolean mask where values were set to zero (True = unrealistic).
    """

    # Convert to arrays
    Hs = np.atleast_1d(Hs).astype(float)
    L  = np.atleast_1d(L).astype(float)
    k  = np.atleast_1d(k).astype(float)
    T  = np.atleast_1d(T).astype(float)
    h  = np.atleast_1d(h).astype(float)

    # Work on copies
    Hs_corrected = np.copy(Hs)
    mask_unrealistic = np.zeros_like(Hs, dtype=bool)

    # Identify valid wave conditions (ignore zeros)
    valid_mask = (Hs > 0) & (L > 0) & (k > 0) & (T > 0) & (h > 0)

    # Perform checks only where valid
    if np.any(valid_mask):
        Hv, Lv, kv, Tv, hv = Hs[valid_mask], L[valid_mask], k[valid_mask], T[valid_mask], h[valid_mask]

        # Breaking and steepness criteria
        breaking = Hv / hv > 0.78
        steep = Hv / Lv > 0.142

        # k–L mismatch
        kL_mismatch = np.abs(kv * Lv - 2 * np.pi) / (2 * np.pi) > tol

        # Dispersion relation mismatch
        L_disp = (g * Tv**2) / (2 * np.pi) * np.tanh(kv * hv)
        disp_mismatch = np.abs(L_disp - Lv) / Lv > tol

        # Combine all checks
        invalid_phys = breaking | steep | kL_mismatch | disp_mismatch

        # Map back to full array
        mask_unrealistic[valid_mask] = invalid_phys

    # Negative parameters always unrealistic
    mask_unrealistic |= (Hs < 0) | (L < 0) | (k < 0) | (T < 0) | (h < 0)

    # Set unrealistic waves to zero
    Hs_corrected[mask_unrealistic] = 0.0
    
    print(f"\n\n {mask_unrealistic} \n\n")

    return Hs_corrected, mask_unrealistic

