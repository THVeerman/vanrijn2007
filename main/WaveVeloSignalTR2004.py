#
# Author: Thomas Veerman / Bart Grasmeijer
# Date: April 2025
# Description: Funciton to compute the velocity signal under a wave


import numpy as np

def MakeWaveVeloSignal(ubwfor, ubwback, tfor, tback, Tp, Hdirto, nstepsintrawave=201):
    """
    Makes wave velocity signal based on Van Rijn (2004, 2007)

    Parameters:
        ubwfor  : float
            Forward peak orbital velocity [m/s]
        ubwback : float
            Backward peak orbital velocity [m/s]
        tfor : float
            Forward wave period [s]
        tback : float
            Backward wave period [s]
        Tp : float
            Wave spectrum peak period [s]
        Hdirto : float
            Direction where wave go to [degrees]

    Returns:
        udtx : np.ndarray
            Velocity time series in x direction [m/s]
        udty : np.ndarray
            Velocity time series in y direction [m/s]
        wavetime : np.ndarray
            Wave time series [s]
    """

    
    ntime = nstepsintrawave                       # Number of timesteps in which the wave is discretized
    nnn = np.arange(ntime)                        # Indices of timesteps
    dtt = Tp / (ntime-1)                          # Timestep length; Wave is discretized in ntime-1 segments
    wavetime = nnn * dtt                          # Timesteps in seconds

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

    # Initialize arrays
    udt = np.zeros(ntime)
    udt2 = np.zeros(ntime)
    udt1 = np.zeros(ntime)
    dudt = np.zeros(ntime)

    # For forward direction (up to tfor)
    itwfor = wavetime < tfor    
    
    udt[itwfor] = ubwfor * np.sin(np.pi * wavetime[itwfor] / tfor)              # Magnitude of orbital velocity at timestep
    
    udt2[itwfor] = ubwfor * np.sin(np.pi * (wavetime[itwfor] + dtt) / tfor)     # One after
    udt1[itwfor] = ubwfor * np.sin(np.pi * (wavetime[itwfor] - dtt) / tfor)     # One before    
    dudt[itwfor] = Tp / (2 * np.pi) * (udt2[itwfor] - udt1[itwfor]) / (2 * dtt) # At timestep, computed from before and after
    udt[itwfor] = plead1 * udt[itwfor] + dudt[itwfor] * plead2                  # Some modification of udt that incoporates Pangle

    # For backward direction (after tfor)
    itwback = wavetime >= tfor
    
    udt[itwback] = -ubwback * np.sin(np.pi * (wavetime[itwback] - tfor) / tback)
    
    udt2[itwback] = -ubwback * np.sin(np.pi * (wavetime[itwback] + dtt - tfor) / tback) # One after
    udt1[itwback] = -ubwback * np.sin(np.pi * (wavetime[itwback] - dtt - tfor) / tback) # One before
    dudt[itwback] = Tp / (2 * np.pi) * (udt2[itwback] - udt1[itwback]) / (2 * dtt)      # At timestep, computed from before and after
    udt[itwback] = plead1 * udt[itwback] + dudt[itwback] * plead2                       # Some modification of udt that incoporates Pangle

    # Calculate velocity components in x and y directions
    udtx = udt * np.sin(np.radians(Hdirto))
    udty = udt * np.cos(np.radians(Hdirto))
    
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
    
    udtx = np.ones((len(ubwfor), 201)) * np.nan
    udty = np.ones((len(ubwfor), 201)) * np.nan
    wavetime = np.ones((len(ubwfor), 201)) * np.nan
    
    for it in range(len(ubwfor)):
        udtx[it, :], udty[it, :], wavetime[it, :] = MakeWaveVeloSignal(ubwfor[it], ubwback[it], tfor[it], tback[it], tp1[it], Hdirto[it])
    
    print(f'udx: {np.mean(udtx, axis=1)}')
    print(f'udy: {np.mean(udty, axis=1)}')
    
    
    
    
    
    
    