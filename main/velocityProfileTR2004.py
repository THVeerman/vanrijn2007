import numpy as np

# Author: Thomas Veerman / Bart Grasmeijer
# Date: April 2025
# Description: Computes the velocity distribution over the vertical based on Van Rijn's profile (Van Rijn, 1993, Appendix A).
   
"""
This file contains three functions:
    -makeVelocityProfile - old function, computes a profile for both currents and waves
    -MakeVelProfCurrent - makes a velocity profile for currents, using vectorized operations
    -MakeVelProfWave - makes a velocity profile for waves, using vectorized operations


Inputs (across all functions):
    Uw : float - Wave-related flow velocity (ms/) (undertow, but not orbital motion, so it should be zero if waves do not break)
    Hdirto: float - Wave propagation direction (deg)
    Ur : float - Magnitude of depth-averaged flow due to currents alone in the x-direction (m/s)
    Vr : float - Magnitude of depth-averaged flow due to currents alone in the y-direction (m/s)
    d : float - Water depth
    RC : float - Roughness length for current
    RA : float - Apparent bed roughness
    DELm : float - Mixing layer thickness
    aR : float - Reference height
    nrofsigmalevels : int - Number of sigma levels
    Times : float - timesteps in days
        
Returns:
    output : dict - Contains the computed velocity profile data as both an x-y vector and magnitude

NB: 
    -Undertow (Uw) should always be defined as a negative value, as it is a current against the wave direction
    -The profiles computed by this function are independent and have an angle phi with respect to each other
    -For a total velocity profile the two need to be combined, taking account of phi

"""

# In[]    
# Old version that has to be called inside a loop over time
def makeVelocityProfile(Uw, Uc, d, aR, DELm, RC, RA, nrofsigmalevels):
    
    # Parameters -> TO DO: find out what these are  
    alpha1 = 0.5            
    alpha2 = 1.0
    c10 = -1.0 + np.log(30*d / RA)
    c20 = np.log(alpha1 * 30*d / RA)
    c30 = -alpha1 + alpha1 * np.log(alpha1 * 30*d / RA)
    
    if abs(alpha1 - 1.0) < 1e-6 and abs(alpha2 - 1.0) < 1e-6:
        fac1 = 1.0
    else:
        fac1 = c10 / (c30 + 0.375 * c20)
    
    # Velocity at mid depth in wave direction
    ur1 = c20 / c10 * Uw * fac1
    
    # Vertical depth profile
    z = np.empty(nrofsigmalevels)                           # Initialize z
    z[0] = aR                                               # Profile starts at reference height a
    iz = np.arange(1, nrofsigmalevels)                      # Indices, excluding z[0]
    z[1:] = aR * (d / aR) ** (iz / (nrofsigmalevels - 1))   # Logarithmic discretization of depth above reference height

    # Vertical log profiles in the U- and V-direction
    HULP30 = -1.0 + np.log(30.0 * d / RA) # lower term defined once for efficiency
    UDELc = Uc * np.log(30.0 * DELm / RA) / HULP30
    UDELw = Uw * np.log(30.0 * DELm / RA) / HULP30
            
    # Initialize UCz and UWz
    UCz = np.full(nrofsigmalevels, np.nan)  # Current velocity profile
    UWz = np.full(nrofsigmalevels, np.nan)  # Wave-related velocity profile
           
    UCz[(DELm > 0) & (z < DELm)] = UDELc * np.log(30.0 * z[(DELm > 0) & (z < DELm)] / RC) / np.log(30.0 * DELm / RC)
    UWz[(DELm > 0) & (z < DELm)] = fac1 * UDELw * np.log(30.0 * z[(DELm > 0) & (z < DELm)] / RC) / np.log(30.0 * DELm / RC)
    
    # Set velocity above the mixing layer
    UCz[z >= DELm] = Uc * np.log(30.0 * z[z >= DELm] / RA) / HULP30
    UWz[z >= DELm] = fac1 * Uw * np.log(30.0 * z[z >= DELm] / RA) / HULP30
    
    # Set velocity to zero at depths below the roughness length
    UCz[z <= RC / 30.0] = 0.0
    UWz[z <= RC / 30.0] = 0.0
    
    UWz[z > alpha1 * d] = ur1 * (1.0 - ((z[z > alpha1 * d] - alpha1 * d) / ((alpha2 - alpha1) * d)) ** 3)
    UWz[z > alpha2 * d] = 0.0
       
    return UWz, UCz, z


# In[]
# Testing to see if computing two separate current profiles and combining them is equivalent to doing one from magnitude
def MakeVelProfCurrents(Ur, Vr, d, aR, DELm, RC, RA, nrofsigmalevels, Times):
    
    # Vertical depth profile
    z = np.empty([len(Times), nrofsigmalevels])                # Initialize
    z[:, 0] = aR                                               # Profile starts at reference height a
    iz = np.vstack([np.arange(1, nrofsigmalevels)]*len(Times)) # Indices, excluding z[0], shape(Times, nrofsignmalevels-1)
  
    for zlvl in range(0,nrofsigmalevels-1):
        z[:, zlvl+1] = aR * (d / aR) ** (iz[:,zlvl] / (nrofsigmalevels - 1))   # Logarithmic discretization of depth above reference height


    # Velocity at the edge of the boundary layer
    HULP30 = -1.0 + np.log(30.0 * d / RA) # lower term defined once for efficiency
    UDELc = Ur * np.log(30.0 * DELm / RA) / HULP30
    VDELc = Vr * np.log(30.0 * DELm / RA) / HULP30
    
    """
    The handling of the mixing layer thickness is different in the TR2004 Fortran code when
    compared with the original code. The reason is unclear. This has some effect on velocity profiles.
    According to VR1993 30*DELm is used here instead of 90*DELw. The 2007 papers do not give this alternative formula.
    """
            
    # Initialize UCz and UWz
    Uz = np.full((len(Times), nrofsigmalevels), np.nan)  # Current velocity
    Vz = np.full((len(Times), nrofsigmalevels), np.nan) # Wave-related velocity

    # Reshape variables for linearized operation (only inside this function)          
    DELm = np.repeat(DELm[:, np.newaxis], nrofsigmalevels, axis=1)
    UDELc = np.repeat(UDELc[:, np.newaxis], nrofsigmalevels, axis=1)
    VDELc = np.repeat(VDELc[:, np.newaxis], nrofsigmalevels, axis=1)
    RC = np.repeat(RC[:, np.newaxis], nrofsigmalevels, axis=1)
    RA = np.repeat(RA[:, np.newaxis], nrofsigmalevels, axis=1)
    Ur = np.repeat(Ur[:, np.newaxis], nrofsigmalevels, axis=1)
    Vr = np.repeat(Vr[:, np.newaxis], nrofsigmalevels, axis=1)
    HULP30 = np.repeat(HULP30[:, np.newaxis], nrofsigmalevels, axis=1)
    d = np.repeat(d[:, np.newaxis], nrofsigmalevels, axis=1)

    # Set velocity inside the mixing layer, if there is one
    inside_mixinglyr = (DELm > 0) & (z < DELm)
    
    Uz[inside_mixinglyr] = (UDELc[inside_mixinglyr] * np.log(30.0 * z[inside_mixinglyr] / RC[inside_mixinglyr]) / 
                            np.log(30.0 * DELm[inside_mixinglyr] / RC[inside_mixinglyr]))
    
    Vz[inside_mixinglyr] = (VDELc[inside_mixinglyr] * np.log(30.0 * z[inside_mixinglyr] / RC[inside_mixinglyr]) / 
                            np.log(30.0 * DELm[inside_mixinglyr] / RC[inside_mixinglyr]))
    
    # Set velocity above the mixing layer
    above_mixinglyr = z >= DELm
    
    Vz[above_mixinglyr] = Vr[above_mixinglyr] * np.log(30.0 * z[above_mixinglyr] / RA[above_mixinglyr]) / HULP30[above_mixinglyr]
    Uz[above_mixinglyr] = Ur[above_mixinglyr] * np.log(30.0 * z[above_mixinglyr] / RA[above_mixinglyr]) / HULP30[above_mixinglyr]

    # Set velocity to zero at depths below the roughness length
    Uz[z <= RC / 30.0] = 0.0
    Vz[z <= RC / 30.0] = 0.0
    
    UCz = np.sqrt(Vz**2 + Uz**2) # magnitude of current profile
      
    output = {'UCz': UCz,
              'Vz': Vz,
             'Uz': Uz,
             'zvel': z}
    
    return output

# In[]

def MakeVelProfWaves(Uw, Hdirto, d, aR, DELm, RC, RA, nrofsigmalevels, Times):
    
    """
    Notes from the Fortran code comments:
      -Ur is defined with respect to the wave dir. 
      -Ur is always negative, which means against the wave dir.
      -If phi=180 (waves against current), then Ur cos(phi) will be positive (Ur and Vr in same direction)
    
    
    The Ur in this comment should be read as Uw, while Vr is the overall current direction (UCz).
    """

    # Parameters for shape of wave profile above the mixing layer 
    alpha1 = 0.5            
    alpha2 = 1.0
    c10 = -1.0 + np.log(30*d / RA)
    c20 = np.log(alpha1 * 30*d / RA)
    c30 = -alpha1 + alpha1 * np.log(alpha1 * 30*d / RA)
    
    if abs(alpha1 - 1.0) < 1e-6 and abs(alpha2 - 1.0) < 1e-6:
        fac1 = 1.0
    else:
        fac1 = c10 / (c30 + 0.375 * c20)
           
    """
    In VR1993 Appendix A there is no formulation for UWz (there indicated as Vδ) above the mixing layer.
    In the Fortran code for TR2004, it is stated that the profile is logarithmic in the lower half (z<DELm)
    and a power profile curving to zero in the upper half (z>DELm). I have not found (or extensively looked for) 
    a source with motivation for this shape of the profile or for the calibration of the parameters given above.
    """
    
    # Velocity at mid depth in wave direction
    ur1 = c20 / c10 * Uw * fac1
    
    # Vertical depth profile
    z = np.empty([len(Times), nrofsigmalevels])                # Initialize
    z[:, 0] = aR                                               # Profile starts at reference height a
    iz = np.vstack([np.arange(1, nrofsigmalevels)]*len(Times)) # Indices, excluding z[0], shape(Times, nrofsignmalevels-1)
  
    for zlvl in range(0,nrofsigmalevels-1):
        z[:, zlvl+1] = aR * (d / aR) ** (iz[:,zlvl] / (nrofsigmalevels - 1))   # Logarithmic discretization of depth above reference height


    # Velocity at the edge of the boundary layer
    HULP30 = -1.0 + np.log(30.0 * d / RA) # lower term defined once for efficiency
    UDELw = Uw * np.log(30.0 * DELm / RA) / HULP30
            
    # Initialize UWz
    UWz = np.full((len(Times), nrofsigmalevels), np.nan) # Wave-related velocity
    

    # Reshape variables for linearized operation (only inside the function)          
    DELm = np.repeat(DELm[:, np.newaxis], nrofsigmalevels, axis=1)
    UDELw = np.repeat(UDELw[:, np.newaxis], nrofsigmalevels, axis=1)
    RC = np.repeat(RC[:, np.newaxis], nrofsigmalevels, axis=1)
    RA = np.repeat(RA[:, np.newaxis], nrofsigmalevels, axis=1)
    fac1 = np.repeat(fac1[:, np.newaxis], nrofsigmalevels, axis=1)
    Uw = np.repeat(Uw[:, np.newaxis], nrofsigmalevels, axis=1)
    HULP30 = np.repeat(HULP30[:, np.newaxis], nrofsigmalevels, axis=1)
    d = np.repeat(d[:, np.newaxis], nrofsigmalevels, axis=1)
    ur1 = np.repeat(ur1[:, np.newaxis], nrofsigmalevels, axis=1)
    Hdirto = np.repeat(Hdirto[:, np.newaxis], nrofsigmalevels, axis=1)

    # Set velocity inside the mixing layer, if there is one
    inside_mixinglyr = (DELm > 0) & (z < DELm)    
    UWz[inside_mixinglyr] = (fac1[inside_mixinglyr] * UDELw[inside_mixinglyr] * np.log(30.0 * z[inside_mixinglyr]/ RC[inside_mixinglyr]) / 
                            np.log(30.0 * DELm[inside_mixinglyr] / RC[inside_mixinglyr]))
    
    # Set velocity above the mixing layer
    above_mixinglyr = z >= DELm
    UWz[above_mixinglyr] = fac1[above_mixinglyr] * Uw[above_mixinglyr] * np.log(30.0 * z[above_mixinglyr] / 
                                                                                RA[above_mixinglyr]) / HULP30[above_mixinglyr]
    
    # Set velocity to zero at depths below the roughness length
    UWz[z <= RC / 30.0] = 0.0
    
    # Velocity profile above mid depth (alpha1*d) curving to zero at the surface (alpha2 * d)
    UWz[z > (alpha1 * d)] = ur1[z > (alpha1 * d)] * (1.0 - ((z[z > (alpha1 * d)] - alpha1 * d[z > (alpha1 * d)]) / ((alpha2 - alpha1) * d[z > (alpha1 * d)])) ** 3)
    UWz[z > (alpha2 * d)] = 0.0
   
    # Compute Cartesian components of the vertical undertow profile
    UWxz = np.sin(np.radians(Hdirto)) * UWz
    UWyz = np.cos(np.radians(Hdirto)) * UWz

    output = {'UWz':UWz,
              'UWxz': UWxz,
              'UWyz': UWyz,
              'zvel': z,
              'fac1': fac1[:,0]} # same value over depth
    
    return output

# In[]
# EXAMPLE / VALIDATION
if __name__ in "__main__":
    
    # Functions for example
    import matplotlib.pyplot as plt
    
    def angle_to_north(Ur, Vr):
        angle_rad = np.arctan2(Ur, Vr)  # atan2(Ur, Vr) gives angle relative to north (positive y-axis)
        angle_deg = np.degrees(angle_rad)  # Convert to degrees
        angle_clockwise = (angle_deg + 360) % 360  # Ensure the angle is in [0, 360] range
        return angle_clockwise  
    
    
    # Define conditions
    Times = np.arange(0, 1, 300/(24*3600))          # Time in days, 5 min steps
    T = 12.25 / 24                                  # Tidal period in days
    z0 = -0.5                                       # Bed level
    d = -z0 + 1.5 * np.sin(2 * np.pi * Times / T)   # Water depth as tidal signal
    d[d<=0] = np.nan                                # Negative depth = dry bed, no flow or transport

    # Depth-averaged flow velocity timeseries
    Uc = 0.5 * np.cos(2 * np.pi * Times / T)     # Flow in V-direction as tidal signal
    Uw = -0.2 * np.ones_like(Uc)                  # Constant undertow in time

    # Vertical discretization
    nrofsigmalevels = 50

    iz = np.arange(1, nrofsigmalevels + 1)                  # Sigma level indices
    z = np.full((len(Times), nrofsigmalevels), np.nan)      # Sigma level depths
    
    # Other parameters required to run the function.    
    aR = np.ones_like(Uc) * 0.02
    RC = np.ones_like(Uc) * 0.005
    RA = np.ones_like(Uc) * 0.1
    DELm = np.ones_like(Uc)  * 0.15

            
    # Initialize UCz and UWz
    UCz = np.full((len(Times), nrofsigmalevels), np.nan)  # Current velocity
    UWz = np.full((len(Times), nrofsigmalevels), np.nan)  # Wave-related velocity
    zvel = np.full((len(Times), nrofsigmalevels), np.nan) # Depth along profile
    
    for it in range(len(Times)):
        UWz[it,:], UCz[it,:], zvel[it,:] = makeVelocityProfile(Uw[it], Uc[it], d[it], aR[it], DELm[it], RC[it], RA[it], nrofsigmalevels)
    
        
    # Velocity input
    Ur =  0.5 * np.ones_like(Times)     # Velocity x component
    Vr =  0.5 * np.ones_like(Times)     # Velocity y component

    # Direction of currents and waves
    Cdir = angle_to_north(Ur, Vr)   # Direction currents go to
    phi = 0                         # Counter-clockwise wave-current angle in degrees
    Hdirto = (Cdir-phi)%360         # Direction waves go to
    
    # Run profile functions    
    outputCurrent = MakeVelProfCurrents(Ur, Vr, d, aR, DELm, RC, RA, nrofsigmalevels, Times)
    outputWaves = MakeVelProfWaves(Uw, Hdirto, d, aR, DELm, RC, RA, nrofsigmalevels, Times)
    
    Uz = outputCurrent['Uz']
    Vz = outputCurrent['Vz']
    UWxz = outputWaves['UWxz']
    UWyz = outputWaves['UWyz']
    
    plt.close('all')

    # 3D-plot
    fig = plt.figure()
    ax = plt.axes(projection ='3d')
     
    # defining all 3 axis
    timestep = 200
    z = zvel[timestep,:]
    x = Uz[timestep,:]
    y = Vz[timestep,:]
     
    # plotting
    ax.plot3D(x, np.zeros_like(x), z, 'green', label='Uz')
    ax.plot3D(np.zeros_like(y), y, z, 'red', label='Vz')
    ax.plot3D(x, y, z, 'blue', label='UCz')
    
    ax.plot3D(UWxz[timestep,:], np.zeros_like(y), z, 'orange', label='UWxz')
    ax.plot3D(np.zeros_like(x), UWyz[timestep,:], z, 'yellow', label='UWyz')
    ax.plot3D(UWxz[timestep,:], UWyz[timestep,:], z, 'purple', label='UWz')
    
    ax.plot3D(np.zeros_like(x), np.zeros_like(y), z, 'black') # zero line vertical
    
    ax.set_title(f'3D plot of velocity profiles - phi={phi} deg.')
    ax.set_xlabel('Velocity in x-direction (m/s)', fontsize=12)
    ax.set_ylabel('Velocity in y-direction (m/s)', fontsize=12)
    ax.set_zlabel('Distance from bed (m)', fontsize=12)
    ax.set_xlim([-0.6, 0.6])  
    ax.set_ylim([-0.6, 0.6])  
    ax.set_zlim([0, np.nanmax(z)])  
    plt.legend()
    
    """
    Observation from 3D figure:
        The vertical step increases logarithmically towards the surface. If the number of vertical layers is too low, the upper profile becomes very crude.
        This is particularly the case for the undertow profile, which can become a straight line from half depth to surface instead of a power-law curve.
    """        
        

