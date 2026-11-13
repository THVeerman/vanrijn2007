# -*- coding: utf-8 -*-
"""
Created on Wed Oct 21 13:24:07 2026

@author: Thomas Veerman

Description:

Wave number from the linear dispersion relation with a uniform current.

Replicates the Fortran ZEROIN/FWL approach (wave length from the Doppler-shifted
dispersion relation, then the intrinsic period tp1 and orbital motion), but returns
NaN instead of stopping when no wave solution exists.

Notation
    w   = 2*pi/Tp          absolute (observed) angular frequency       [rad/s]
    k   = 2*pi/L           wave number                                 [rad/m]
    Ve  = VR*cos(phi)      current component along the wave direction  [m/s]
                           (> 0 following current, < 0 opposing current)
    w'  = w - k*Ve         intrinsic frequency (seen by an observer moving with the current)
    sigma(k) = sqrt(g*k*tanh(k*h))   intrinsic frequency of a wave of number k in still water
"""

import math
import numpy as np
from scipy.optimize import brentq


# ----------------------------------------------------------------------------------
# Building blocks (scalar maths; they are called inside a loop, so math.* is used
# instead of np.* because it is several times faster for scalars)
# ----------------------------------------------------------------------------------

def _sigma(k, h, g):
    """Intrinsic frequency sigma(k) = sqrt(g k tanh(kh)) of a wave in still water."""
    return math.sqrt(g * k * math.tanh(k * h))


def _group_velocity(k, h, g):
    """Intrinsic group velocity cg = d(sigma)/dk (k > 0). cg falls monotonically from sqrt(g h) at k=0 to 0."""
    x = k * h
    # min(.., 700) avoids sinh overflow; the neglected term is < 1e-300
    return 0.5 * _sigma(k, h, g) / k * (1.0 + 2.0 * x / math.sinh(min(2.0 * x, 700.0)))


def _residual(k, w, h, ve, g):
    """
    Dispersion relation on the physical branch:   w - k*Ve - sigma(k) = 0.

    This is the square root of the Fortran form (w - k*Ve)^2 = g k tanh(kh), restricted to w' > 0.
    Squaring adds a spurious root where w' < 0 (a following current can "create" a second root at
    large k). The unsquared form cannot have that root, so no root-selection logic is needed.

    Shape of the residual g(k) = w - k*Ve - sigma(k), with g(0) = w > 0:
      following current (Ve >= 0): g decreases monotonically -> exactly one root.
      opposing current  (Ve <  0): g is convex -> zero or two roots (blocking), the smaller one is physical.
    """
    return w - k * ve - _sigma(k, h, g)


def _bracketed_root(func, lo, hi, args, k_scale, tol):
    """
    Brent root of func on [lo, hi]. Returns NaN when the end points do not have opposite signs
    (instead of raising). An exact zero at an end point is accepted as the root.
    """
    f_lo = func(lo, *args)
    f_hi = func(hi, *args)
    if f_lo == 0.0:
        return lo
    if f_hi == 0.0:
        return hi
    if (f_lo > 0.0) == (f_hi > 0.0):
        return np.nan
    return brentq(func, lo, hi, args=args, xtol=tol * k_scale, rtol=max(tol, 1e-14), maxiter=200)


# ----------------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------------

def disper(w, h, VR, phi, g=9.81, tol=1e-10):
    """
    Wave number k [rad/m] of a wave on a uniform current, from the linear dispersion relation

        (w - k*Ve)^2 = g*k*tanh(k*h),      Ve = VR*cos(phi),   w - k*Ve > 0.

    Returns NaN if no propagating wave exists (blocked by an opposing current) or if the inputs
    are not physical.

    Parameters
    ----------
    w   : angular wave frequency 2*pi/Tp (rad/s), must be > 0
    h   : water depth (m), must be > 0
    VR  : current speed (m/s), >= 0
    phi : angle between wave propagation direction and current direction (rad).
          cos(phi) > 0 -> following current, cos(phi) < 0 -> opposing current.
    g   : gravitational acceleration (m/s^2)
    tol : relative accuracy of k (default 1e-10). The Fortran code stops at about 1e-3.

    Algorithm
    ---------
    The physical wave number is the SMALLEST positive root of w - k*Ve = sigma(k). It is found in
    three steps, each with a bracket that is guaranteed by the maths (no scanning, no guessing):

    1. No-current wave number k0, from w = sigma(k0).
       This is the starting point for the bracket. Bounds: k0 >= w^2/g (tanh <= 1) and
       k0 <= k_up (from tanh(x) >= x/(1+x)), so [w^2/g, k_up] always brackets k0.
       (Fortran does the same in its first ZEROIN call with VR = 0.)

    2. If |Ve| is negligible (< 1e-8 m/s): k = k0.

    3. With a current, split by direction:

       a) Following current (Ve > 0): the current stretches the waves, so k < k0.
          The residual at k0 is -k0*Ve < 0 and at k = 0 it is +w > 0, so the root is in [0, k0].

       b) Opposing current (Ve < 0): the current compresses the waves, so k > k0.
          Waves can only propagate while the wave group can make headway against the current,
          i.e. while the group velocity cg(k) exceeds |Ve|. Beyond the blocking point k*, where
          cg(k*) = |Ve|, the waves are carried back and no solution exists. Therefore:
            - If cg(k0) <= |Ve|: blocked already at k0 -> NaN.
              (In shallow water this always happens when |Ve| >= sqrt(g h), because cg <= sqrt(g h).)
            - Otherwise solve cg(k*) = |Ve| for k* in [k0, 2g/Ve^2]. The upper end is safe because
              cg(k) <= sqrt(g/k).
            - The residual is smallest at k*. If it is still positive there, the curve never touches
              zero: waves cannot propagate against this current -> NaN.
            - Otherwise the physical root lies in [k0, k*]; the second root lies beyond k* and is the
              blocking root, which is excluded by construction.

    Differences from the Fortran version: it brackets L in [0.2 L0, 4 L0], which stops with an error
    for very strong following currents and in a thin window just below blocking, where both roots
    fall inside the bracket. This version has no such window.
    """
    # ---- Guard: physical inputs ----
    if not all(np.isfinite([w, h, VR, phi])) or w <= 0.0 or h <= 0.0 or VR < 0.0:
        return np.nan

    ve = VR * math.cos(phi)

    # ---- Step 1: wave number without current ----
    k_deep = w**2 / g                                                 # deep-water value, lower bound
    k_up = (w**2 * h + math.sqrt(w**4 * h**2 + 4.0 * g * h * w**2)) / (2.0 * g * h)  # upper bound
    # Mathematically f(k_deep) = w^2 (1 - tanh(k_deep h)) >= 0. In deep water tanh rounds to 1, so
    # rounding can make it a tiny NEGATIVE number, which would look like "no sign change". If it is
    # zero to within rounding (1e-12 relative, a k error of the same size), deep water applies and k0 = k_deep.
    if w**2 - g * k_deep * math.tanh(k_deep * h) <= 1e-12 * w**2:
        k0 = k_deep
    else:
        k0 = _bracketed_root(lambda k: w**2 - g * k * math.tanh(k * h), k_deep, k_up, (), k_deep, tol)
        if not np.isfinite(k0):
            return np.nan

    # ---- Step 2: negligible current ----
    if abs(ve) < 1e-8:
        return k0

    args = (w, h, ve, g)

    # ---- Step 3a: following current: root in [0, k0] ----
    if ve > 0.0:
        return _bracketed_root(_residual, 0.0, k0, args, k0, tol)

    # ---- Step 3b: opposing current ----
    v_opp = -ve
    # Blocked already at the no-current wave number?
    if _group_velocity(k0, h, g) <= v_opp:
        return np.nan
    # Blocking wave number k*: where the group velocity equals the current speed
    k_star = _bracketed_root(lambda k: _group_velocity(k, h, g) - v_opp,
                             k0, 2.0 * g / v_opp**2, (), k0, tol)
    if not np.isfinite(k_star):
        return np.nan
    # At k* the residual is at its minimum; if it is still > 0 there is no wave
    if _residual(k_star, *args) > 0.0:
        return np.nan
    # Physical root between the no-current value (residual > 0) and blocking (residual <= 0)
    return _bracketed_root(_residual, k0, k_star, args, k0, tol)


# ----------------------------------------------------------------------------------
# Call section: wave number and orbital motion for a time series
# ----------------------------------------------------------------------------------

def wave_orbital_motion(Tp, Hs, d, flowmag, phi, min_period=1.0, g=9.81):
    """
    Wave number, wave length, intrinsic period and orbital motion for arrays of equal length.
    Timesteps without a propagating wave get k = NaN in the solver; here these are mapped to
    zero wave motion so that NaN does not propagate into the sediment transport.

    No wave motion (all wave outputs 0, flag True in no_wave_mask) is used when
      - Tp < min_period (Fortran: TP < 1 s -> no wave motion), set min_period = 0 to disable,
      - the current blocks the waves (physically: waves cannot propagate against a current
        whose strength exceeds the group velocity of the waves),
      - inputs are not finite or depth <= 0 (Fortran: stops on depth <= 0).
    The current-only bedload should be used for the masked timesteps.
    """
    Tp, Hs, d, flowmag, phi = (np.asarray(a, dtype=float) for a in (Tp, Hs, d, flowmag, phi))
    k = np.full(Tp.shape, np.nan)
    for i in range(len(k)):
        if Tp[i] >= min_period and Tp[i] > 0.0:
            k[i] = disper(2.0 * np.pi / Tp[i], d[i], flowmag[i], phi[i], g=g)

    no_wave_mask = ~np.isfinite(k)
    k_s = np.where(no_wave_mask, 1.0, k)              # dummy value: avoids warnings; results masked below

    ve = flowmag * np.cos(phi)
    w = 2.0 * np.pi / np.where(Tp > 0.0, Tp, np.nan)  # absolute frequency
    w_intr = w - k_s * ve                             # intrinsic frequency w' (> 0 for any valid root)

    # Peak orbital excursion at the bed. Fortran sets it to 0 for k*h > 50 (sinh^-1 < 1e-21).
    kd = k_s * d
    abw = np.where(no_wave_mask | (kd > 50.0), 0.0, Hs / (2.0 * np.sinh(np.minimum(kd, 50.0))))

    wavelen = np.where(no_wave_mask, 0.0, 2.0 * np.pi / k_s)
    # Intrinsic peak period; identical to Tp/(1 - Ve*Tp/L) but without division by L
    tp1 = np.where(no_wave_mask, 0.0, 2.0 * np.pi / w_intr)
    # Peak orbital velocity, ubw = 2*pi*abw/tp1 = abw*w'
    ubw = np.where(no_wave_mask, 0.0, abw * w_intr)

    return k, wavelen, tp1, abw, ubw, no_wave_mask


def check_wave_realism(Hs, L, k, h, max_depth_ratio=0.78, max_steepness=0.142, raise_error=False):
    """
    Check the wave height against two physical limits and report violations on the console.
    The wave height is NOT changed; the returned mask lets the caller decide what to do.
    
    
    This may be useful when using wave buoy data in combination with water depth from a model.
    If wave parameters are delivered by a model already, this check can be skipped.
 

    Limits (both are regular-wave limits; Hs of irregular waves usually breaks at a lower ratio,
    so a violation is a strong sign of inconsistent input, not a fine-tuned breaking criterion):
      1. Depth-limited breaking:  Hs / h <= max_depth_ratio (default 0.78, solitary wave limit).
      2. Steepness (Miche):       Hs / L <= max_steepness * tanh(k*h) (default 0.142). The tanh
         factor lowers the limit in shallow water, where it equals max_steepness * k*h.
 
    Timesteps with no wave or no depth (Hs, L, k or h not finite or <= 0) are skipped. These are
    the "no wave" cases from wave_orbital_motion (no_wave_mask), and dry points.
 
    Parameters
    ----------
    Hs, L, k, h : array_like
        Wave height (m), wave length (m), wave number (rad/m) and water depth (m), same length.
    max_depth_ratio : float, optional
        Maximum Hs/h (default 0.78).
    max_steepness : float, optional
        Deep-water maximum Hs/L (default 0.142).
    raise_error : bool, optional
        If True, raise a ValueError when any limit is exceeded, after printing the warning.
        If False (default), only print.
 
    Returns
    -------
    unrealistic : ndarray of bool
        True where at least one limit is exceeded. Use it e.g. to cap or exclude those timesteps.
    """
    Hs, L, k, h = (np.atleast_1d(np.asarray(a, dtype=float)) for a in (Hs, L, k, h))
 
    # Only check timesteps with a wave and a depth; comparisons with NaN are False, so NaN is skipped too
    valid = (Hs > 0) & (L > 0) & (k > 0) & (h > 0)
 
    # np.where keeps invalid entries from producing divide/overflow warnings; they are masked by 'valid'
    h_s = np.where(valid, h, 1.0)
    L_s = np.where(valid, L, 1.0)
    k_s = np.where(valid, k, 1.0)
 
    too_deep_ratio = valid & (Hs / h_s > max_depth_ratio)
    too_steep = valid & (Hs / L_s > max_steepness * np.tanh(k_s * h_s))
 
    checks = {
        f"Hs/h > {max_depth_ratio} (depth-limited breaking)": too_deep_ratio,
        f"Hs/L > {max_steepness}*tanh(kh) (steepness limit)": too_steep,
    }
 
    n_valid = int(valid.sum())
    messages = []
    for condition, mask in checks.items():
        n_bad = int(mask.sum())
        if n_bad > 0:
            messages.append(f"{n_bad} of {n_valid} timesteps with waves violate {condition}; "
                            f"max Hs = {Hs[mask].max():.2f} m")
 
    unrealistic = too_deep_ratio | too_steep
    if messages:
        text = "Unrealistic wave heights: " + " | ".join(messages)
        print("WARNING: " + text)
        if raise_error:
            raise ValueError(text)
 
    return unrealistic
 
#%%    
# ----------------------------------------------------------------------------------
# Examples (run this file directly: python wave_number.py)
# ----------------------------------------------------------------------------------
 
if __name__ == "__main__":
    import matplotlib.pyplot as plt
 
    # ---- Example 1: a single wave number ----
    Tp, h = 4.0, 2.0                                     # peak period (s), water depth (m)
    w = 2.0 * np.pi / Tp
    print(f"Example 1: single wave, Tp = {Tp} s, h = {h} m")
    for label, VR, phi in [("no current", 0.0, 0.0),
                           ("following current 1 m/s", 1.0, 0.0),
                           ("opposing current 1 m/s", 1.0, np.pi),
                           ("opposing current 4 m/s (blocked)", 4.0, np.pi)]:
        k_ex = disper(w, h, VR, phi)
        L_ex = 2.0 * np.pi / k_ex                         # NaN propagates: no wave
        print(f"  {label:34s} k = {k_ex:7.4f} 1/m   L = {L_ex:7.2f} m")
 
    # ---- Example 2: wave length and orbital velocity versus current ----
    # Ve > 0: following current (waves lengthen); Ve < 0: opposing current (waves shorten, then block)
    Ve = np.linspace(-4.0, 4.0, 321)                      # current component along wave direction (m/s)
    Hs_ex = 1.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for depth, colour in [(5.0, "tab:blue"), (10.0, "tab:orange"), (30.0, "tab:green")]:
        VR_arr = np.abs(Ve)
        phi_arr = np.where(Ve >= 0.0, 0.0, np.pi)         # phi = 0 following, pi opposing
        k_arr, L_arr, tp1_arr, abw_arr, ubw_arr, blocked = wave_orbital_motion(
            Tp * np.ones_like(Ve), Hs_ex * np.ones_like(Ve), depth * np.ones_like(Ve), VR_arr, phi_arr)
        L_plot = np.where(blocked, np.nan, L_arr)         # leave gaps where waves are blocked
        ubw_plot = np.where(blocked, np.nan, ubw_arr)
        ax1.plot(Ve, L_plot, color=colour, label=f"h = {depth:g} m")
        ax2.plot(Ve, ubw_plot, color=colour, label=f"h = {depth:g} m")
 
    ax1.set(xlabel="current along wave direction Ve (m/s)", ylabel="wave length L (m)",
            title=f"Wave length, Tp = {Tp:g} s")
    ax2.set(xlabel="current along wave direction Ve (m/s)", ylabel="peak orbital velocity at bed (m/s)",
            title=f"Orbital velocity, Hs = {Hs_ex:g} m")
    for ax in (ax1, ax2):
        ax.axvline(0.0, color="grey", lw=0.8)
        ax.grid(alpha=0.3)
    ax1.legend(title="curves end at blocking", loc="upper left")
    # (the right panel uses the same colours, so it needs no legend of its own)
    fig.tight_layout()
 
    # ---- Example 3: a short time series with blocking and a realism check ----
    print("\nExample 3: time series with the realism check")
    Tp_ts = np.array([8.0, 8.0, 6.0, 8.0, 0.5])           # last step: period < 1 s -> no wave motion
    Hs_ts = np.array([1.0, 1.0, 1.0, 3.5, 1.0])
    d_ts = np.array([10.0, 10.0, 10.0, 4.0, 10.0])
    VR_ts = np.array([0.0, 1.0, 3.0, 0.0, 0.0])
    phi_ts = np.array([0.0, np.pi, np.pi, 0.0, 0.0])
    k_ts, L_ts, tp1_ts, abw_ts, ubw_ts, no_wave = wave_orbital_motion(Tp_ts, Hs_ts, d_ts, VR_ts, phi_ts)
    print("  no-wave mask:", no_wave)                     # steps where current-only transport should be used
    print("  ubw (m/s):   ", np.round(ubw_ts, 3))
    too_high = check_wave_realism(Hs_ts, L_ts, k_ts, d_ts)  # prints a warning for step 3 (Hs/h = 0.875)
    print("  unrealistic: ", too_high)
