#
# Author: Thomas Veerman / Bart Grasmeijer
# Date: April 2025
# Description: Funciton to compute the velocity signal under a wave


import numpy as np

def MakeWaveVeloSignal(ubwfor, ubwback, tfor, tback, Tp, Hdirto, nstepsintrawave=201):
    """
    Makes wave velocity signal based on Van Rijn (2004, 2007)

    Parameters:
        ubwfor  : float or array_like
            Forward peak orbital velocity [m/s]
        ubwback : float or array_like
            Backward peak orbital velocity [m/s]
        tfor : float or array_like
            Forward wave period [s]
        tback : float or array_like
            Backward wave period [s]
        Tp : float or array_like
            Wave spectrum peak period [s]
        Hdirto : float or array_like
            Direction where wave go to [degrees]

    Returns:
        udtx : np.ndarray
            Velocity time series in x direction [m/s] - shape (len(time), nstepsintrawave)
        udty : np.ndarray
            Velocity time series in y direction [m/s] - shape (len(time), nstepsintrawave)
        wavetime : np.ndarray
            Wave time series [s] - shape (len(time), nstepsintrawave)
    """
    # Convert inputs to numpy arrays and ensure they are 1D
    ubwfor = np.atleast_1d(ubwfor)
    ubwback = np.atleast_1d(ubwback)
    tfor = np.atleast_1d(tfor)
    tback = np.atleast_1d(tback)
    Tp = np.atleast_1d(Tp)
    Hdirto = np.atleast_1d(Hdirto)
    
    # All inputs should have the same length
    ntimes = len(ubwfor)
    ntime = nstepsintrawave                       # Number of timesteps in which the wave is discretized
    nnn = np.arange(ntime)                        # Indices of timesteps
    
    # Phase lead angle
    # Comment from fortran code:
    #   According to Nielsen the phase lead angle is: Pangle=40 degrees
    #   Phase lead angle (Pangle)=0 yields no effect
    # So this does nothing unless Pangle is set to nonzero.
    Pangle = 0
    plead1 = np.cos(np.radians(Pangle))
    plead2 = np.sin(np.radians(Pangle)) 
    
    """
    Phase lead angle: 
        Difference in phase between the oscillatory free-stream velocity (induced by surface waves) and the near-bed velocity response within the wave boundary layer.
        If waves breaking onshore is an important part of your model, Pangle should probably be nonzero. 
        For details, see e.g. Nielsen & Callaghan (2003): Shear stress and sediment transport calculations for sheet flow under waves.
    """

    # Vectorized computation for all time steps
    dtt = Tp / (ntime-1)                          # Shape: (ntimes,)
    wavetime = nnn[None, :] * dtt[:, None]        # Shape: (ntimes, ntime)

    # Initialize arrays
    udt = np.zeros((ntimes, ntime))
    udt2 = np.zeros((ntimes, ntime))
    udt1 = np.zeros((ntimes, ntime))
    dudt = np.zeros((ntimes, ntime))

    # For forward direction (up to tfor) - vectorized
    itwfor = wavetime < tfor[:, None]    # Shape: (ntimes, ntime)
    
    udt[itwfor] = (ubwfor[:, None] * np.sin(np.pi * wavetime / tfor[:, None]))[itwfor]   # Magnitude of orbital velocity at timestep
    
    udt2[itwfor] = (ubwfor[:, None] * np.sin(np.pi * (wavetime + dtt[:, None]) / tfor[:, None]))[itwfor] # Velocity at next timestep
    udt1[itwfor] = (ubwfor[:, None] * np.sin(np.pi * (wavetime - dtt[:, None]) / tfor[:, None]))[itwfor] # Velocity at previous timestep
    dudt[itwfor] = (Tp[:, None] / (2 * np.pi) * (udt2 - udt1) / (2 * dtt[:, None]))[itwfor] # Time derivative of velocity
    udt[itwfor] = (plead1 * udt + dudt * plead2)[itwfor] # Apply phase lead adjustment of udt

    # For backward direction (after tfor) - vectorized
    itwback = wavetime >= tfor[:, None]   # Shape: (ntimes, ntime)
    
    udt[itwback] = (-ubwback[:, None] * np.sin(np.pi * (wavetime - tfor[:, None]) / tback[:, None]))[itwback]
    
    udt2[itwback] = (-ubwback[:, None] * np.sin(np.pi * (wavetime + dtt[:, None] - tfor[:, None]) / tback[:, None]))[itwback] # Velocity at next timestep
    udt1[itwback] = (-ubwback[:, None] * np.sin(np.pi * (wavetime - dtt[:, None] - tfor[:, None]) / tback[:, None]))[itwback] # Velocity at previous timestep
    dudt[itwback] = (Tp[:, None] / (2 * np.pi) * (udt2 - udt1) / (2 * dtt[:, None]))[itwback] # Time derivative of velocity
    udt[itwback] = (plead1 * udt + dudt * plead2)[itwback]  # Apply phase lead adjustment of udt

    # Calculate velocity components in x and y directions
    udtx = udt * np.sin(np.radians(Hdirto[:, None]))  # Shape: (ntimes, ntime)
    udty = udt * np.cos(np.radians(Hdirto[:, None]))  # Shape: (ntimes, ntime)

    """
    Sine and cosine may seem flipped, but directions are in reference to north, 
    so if the waves are directed due North, udtx is zero, and if waves are directed due East, udty is zero.
    """

    return udtx, udty, wavetime
    
# Example
if "__main__" in __name__:
    
    ubwfor = np.arange(0.1, 0.8, 0.05).T
    ubwback = np.ones_like(ubwfor) * 0.4
    tp1 = np.ones_like(ubwfor) * 5.5
    tfor =np.ones_like(ubwfor) *  3
    tback =np.ones_like(ubwfor) *  tp1 - tfor
    Hdirto = np.ones_like(ubwfor) *  90
    
    # Original loop-based approach
    udtx_loop = np.ones((len(ubwfor), 201)) * np.nan
    udty_loop = np.ones((len(ubwfor), 201)) * np.nan
    wavetime_loop = np.ones((len(ubwfor), 201)) * np.nan
    
    for it in range(len(ubwfor)):
        udtx_loop[it, :], udty_loop[it, :], wavetime_loop[it, :] = MakeWaveVeloSignal(ubwfor[it], ubwback[it], tfor[it], tback[it], tp1[it], Hdirto[it])
    
    # Vectorized approach
    udtx_vec, udty_vec, wavetime_vec = MakeWaveVeloSignal(ubwfor, ubwback, tfor, tback, tp1, Hdirto)
    
    print(f'Loop udx mean: {np.mean(udtx_loop, axis=1)}')
    print(f'Vec udx mean: {np.mean(udtx_vec, axis=1)}')
    print(f'Loop udy mean: {np.mean(udty_loop, axis=1)}')
    print(f'Vec udy mean: {np.mean(udty_vec, axis=1)}')
    print(f'Difference in udtx: {np.max(np.abs(udtx_loop - udtx_vec))}')
    print(f'Difference in udty: {np.max(np.abs(udty_loop - udty_vec))}')
    print(f'Difference in wavetime: {np.max(np.abs(wavetime_loop - wavetime_vec))}')
    
    
    
    
    
    
    