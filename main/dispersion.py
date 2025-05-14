# AUTHOR: Thomas Veerman
# CREATED: April 2025
# DESCRIPTION: Dispersion relationship to compute wave number, taking into account the effect of currents

import numpy as np
from scipy.optimize import root_scalar

# Dispersion equation which is used in convergence method below
def dispersion_eq(k, w, h, VR, phi, g=9.81):
    
    Ve = VR * np.cos(phi)  # Effective current velocity
    w_prime = w - k * Ve   # Adjusted frequency due to current
    
    return (w_prime ** 2) - g * k * np.tanh(k * h)  # Should equal zero at correct k



def disper(w, h, VR, phi, g=9.81, tol=1e-8, max_iter=100):
    """
    Computes the wave number `k` from the dispersion relation, accounting for current effects.
    Uses the Brent root-finding method when possible, with a fallback to fixed-point iteration 
    if the root is not bracketed (which Brent requires).
    
    The Brent method is a robust hybrid technique combining bisection, secant, and inverse quadratic interpolation.
    It requires the function to change sign over the interval, so the root k for which f(k)=0 lies within [kmin,kmax].
    
    The method fails if the the initial guess for kmin and kmax does not bracket the root k.
    Another point of failure is too few iterations to converge on a solution, in which case tol or max_iter can be adjusted.
    
    This function is set up to be efficient, as it has to be run inside a loop. First, a realistic, narrow bracket and low amount
    of iterations is taken. If this fails, a check is performed to see if any real solutions for k exist in a wider range. 
    If a single real solution is detected, the root-finding method is tried again. If multiple solutions exist, this may be
    an edge case representing unrealistic conditions.
    
    If the current moves too strongly against the waves, the waves cannot propagate. In this case, no real solution for k exists.
    If root bracketing fails twice, the function checks if any solution for k exists. If it does not, NaN is returned.
    If a solution exists but is not found, adjust bracketing/iteration.

    Parameters:
        w : float
            Angular wave frequency (rad/s).
        h : float
            Water depth (m).
        VR : float
            Magnitude of uniform current velocity (m/s).
        phi : float
            Angle (radians) between wave direction and current.
        g : float, optional
            Acceleration due to gravity (default: 9.81 m/s²).
        tol : float, optional
            Tolerance for convergence in fallback iteration.
        max_iter : int, optional
            Maximum iterations.
    """
    
    # ---- First attempt: narrow bracket ----
    k_min = 1e-2 / (h + 1)
    k_max = 2 * w**2 / (g * np.tanh(w**2 * h / g))
    
    f_min = dispersion_eq(k_min, w, h, VR, phi, g)
    f_max = dispersion_eq(k_max, w, h, VR, phi, g)
    
    if np.sign(f_min) != np.sign(f_max):
        sol = root_scalar(
            dispersion_eq,
            args=(w, h, VR, phi, g),
            bracket=[k_min, k_max],
            method='brentq',
            options={'maxiter': max_iter}
        )
        if sol.converged:
            return sol.root
    
    # ---- Fallback: scan wide range to assess root behavior ----
    Ve = VR * np.cos(phi)
    k_range = np.logspace(-4, 4, 2000 if h < 0.1 else 1000) # Higher resolution for shallow water
    f_vals = (w - k_range * Ve)**2 - g * k_range * np.tanh(k_range * h)
    sign_changes = np.where(np.diff(np.sign(f_vals)) != 0)[0]
    
    """
    If a sign change exists within f_vals, a real solution for k exists.
    In some edge cases, more sign changes may occur. It is assumed these are physically unrealistic scenarios.
    """
    
    if len(sign_changes) == 0:
        if __name__ in "__main__":
            print("Wave cannot propagate: no real root. k=NaN")
        return np.nan
    elif len(sign_changes) > 1:
        if __name__ in "__main__":
            print("Multiple real roots found: non-physical. k=NaN")
        return np.nan
    else:
        # ---- Exactly one sign change: retry Brent on isolated interval ----
        i = sign_changes[0]
        k1 = k_range[i]
        k2 = k_range[i + 1]
        f1 = dispersion_eq(k1, w, h, VR, phi, g)
        f2 = dispersion_eq(k2, w, h, VR, phi, g)
        
        if np.sign(f1) != np.sign(f2):
            sol = root_scalar(
                dispersion_eq,
                args=(w, h, VR, phi, g),
                bracket=[k1, k2],
                method='brentq',
                options={'maxiter': max_iter}
            )
            if sol.converged:
                return sol.root
        
        if __name__ in "__main__":
            print("Root detected but Brent failed even on isolated interval. k=NaN")
        return np.nan


if __name__ in "__main__":
    
    import matplotlib.pyplot as plt
    
    w = 1.26
    h = 1.4
    VR = 0
    phi = np.radians(0)
    k = disper(w=w, h=h, VR=VR, phi=phi)
    print(f'k = {k:.3f} for w={w:.3f}, h={h:.3f}, VR={VR:.3f}, phi={phi:.3f}\n')
    
    w = 1.26
    h = 0.16
    VR = 0.1
    phi = np.radians(210.4)    
    k = disper(w=w, h=h, VR=VR, phi=phi)
    print(f'k = {k:.3f} for w={w:.3f}, h={h:.3f}, VR={VR:.3f}, phi={phi:.3f}\n')
    
    w = 1.26
    h = 30
    VR = 1.5
    phi = np.radians(210.4)    
    k = disper(w=w, h=h, VR=VR, phi=phi)
    print(f'k = {k:.3f} for w={w:.3f}, h={h:.3f}, VR={VR:.3f}, phi={phi:.3f}\n')
    
    w = 1.26
    h = 0.16
    VR = 1.51
    phi = np.radians(210.4)
    k = disper(w=w, h=h, VR=VR, phi=phi)
    print(f'k = {k:.3f} for w={w:.3f}, h={h:.3f}, VR={VR:.3f}, phi={phi:.3f}\n')
    
    w = 1.26
    h = 0.16
    VR = 1.1
    phi = np.radians(210.4)    
    k = disper(w=w, h=h, VR=VR, phi=phi)
    print(f'k = {k:.3f} for w={w:.3f}, h={h:.3f}, VR={VR:.3f}, phi={phi:.3f}\n')
    
    k=[]
    h=np.arange(0,100,0.05)
    for i in range(len(h)):
        k.append(disper(w=1.26, h=h[i], VR=0.5, phi=np.radians(180)))
    
    plt.figure()
    plt.plot(h,k)
    plt.xlabel('Water depth (m)')
    plt.ylabel('Wave number')