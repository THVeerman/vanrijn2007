
# AUTHOR: Thomas Veerman / Bart Grasmeijer
# CREATED: April 2025
# DESCRIPTION: Main model function of van Rijn's TR2004 model (van Rijn, 2007)

"""

Copyright:
    This software is distributed under an attached license. 
    
"""


# %%
import numpy as np
from scipy.interpolate import interp1d

# Importing the custom functions
from main.dispersion import disper
from main.bedslope import bedslope_bx_by, tanbx_tanby
from main.undertow import undertow
from main.WaveVeloSignalTR2004 import MakeWaveVeloSignal
from main.velocityProfileTR2004 import MakeVelProfCurrents, MakeVelProfWaves
from main.mixingCoeffs import mixingCoeffs
from main.fallVelocitySoulsby import fallVelocitySoulsby
from main.ShieldsCurveSoulsby import ShieldsCurveSoulsby


# Addtional custom functions
def convert_scalars_to_arrays(data_dict:dict):
    """
    Ensures single-value user input is converted to a format accepted by the model.
    
    """
    for key, value in data_dict.items():
        
        # If value is scalar -> convert to 1D single-element array
        if np.isscalar(value):
            data_dict[key] = np.array([value])
            
        # Reshape 0D arrays to be 1D:
        elif isinstance(value, np.ndarray) and value.ndim == 0:
            data_dict[key] = np.array([value])
            
    return data_dict


def validate_velocity(Ur:np.ndarray, Vr:np.ndarray, U1:np.ndarray, V1:np.ndarray):
    """
    Prevents simultaneous user input for both depth-averaged and depth-resolved velocity
    """
    # Check if Ur and Vr are both None
    ur_vr_none = Ur is None and Vr is None
    
    # Check if U1 and V1 are both None
    u1_v1_none = U1 is None and V1 is None

    # Validate the conditions
    if ur_vr_none == u1_v1_none:  # Both are True or both are False
        raise ValueError("Invalid velocity inputs: Either Ur and Vr or U1 and V1 must be input, but not both or neither.")
    
    return True


def filter_opt(opt_dict:dict, nrofsigmalevels:int, maxlen:int=100):
    
    """
    Running long timeseries will result in large output files. Preserving all input values contributes to this and is likely not necessary.
    This function applies a filter to the items in the OPT dictionary, and prevents them from being saved to output if they are array-likes exceeding specified dimensions.
    
    Activation of this function in the model is controlled by the keyword argument keepextensiveinput
    """
    
    max_shape=(maxlen, nrofsigmalevels)
    
    filtered = {}
    for key, value in opt_dict.items():
        
        # Always include booleans
        if isinstance(value, bool):             
            filtered[key] = value
            
        # Include small primitive values
        elif isinstance(value, (int, float, str)):
            filtered[key] = value
            
        # Convert to array to check shape
        elif isinstance(value, (list, tuple, np.ndarray)):
            arr = np.array(value)
            if arr.ndim <= 2 and arr.shape[0] <= max_shape[0] and (arr.shape[1] if arr.ndim > 1 else 1) <= max_shape[1]:
                filtered[key] = value
                
    return filtered

# %%
def TR2004(**kwargs):
    
    """
    The dictionary OPT contains default values for all inputs to the model.
    Any inputs that are not specified by the user when calling the function are taken as default.
    """
    
    # Default options   
    OPT = {
        'Times': np.arange(0, 1, 1/(24*3600)),  # timesteps in days
        'Hs': None,   # wave height per time step
        'Tp': None,   # wave peak period per time step
        'T': None,    # wave period per time step      
        'Hdirto': None,  # wave propagation directions in degrees north
        'U1': None,    # velocity profile in the x-direction per time step - shape [Times, z]
        'V1': None,    # velocity profile in the y-direction per time step - shape [Times, z]
        'Ur': None,    # depth-averaged velocity in the x-direction per time step
        'Vr': None,    # depth-averaged velocity in the y-direction per time step
        'Sx': None,    # local bedslope in the x-positive direction
        'Sy': None,    # local bedslope in the y-positive direction
        'Undertow': None, # magnitude of the time-averaged velocity under waves (m/s)
        'phi': None,     # angle between the main current direction and wave direction (degrees)
        'zvel': None,    # z of velocity profile per time step (m) - can remain None if input velocity profile is equidistantly spaced in the vertical
        # 'zbedt': None,   # bed level per time step (not implemented)
        'd': None,       # depth per time step
        'salt': None,    # salinity per time step
        'salmax': 1.0,   # max salinity for flocculation
        'psand': 1,    # fraction of sand (sum of sand, mud, and gravel must be 1)
        'pmud': 0,     # fraction of mud
        'pclay': 0,      # fraction of clay
        'pgravel': 0,  # fraction of gravel
        'D10': 0.0001,   # D10 of bed material (m)
        'D50': 0.0002,   # D50 of bed material (m)
        'D90': 0.002,    # D90 of bed material (m)
        'rhosand': 1600,  # sand density (kg/m3)
        'wssand': 0.02,   # fall velocity (m/s)
        'wsmud': 0.0005,  # effective settling velocity of mud (m/s)
        'rhomud': 800,  # dry bulk density of mud (kg/m3)
        'g': 9.81,      # gravity acceleration (m/s2)
        'nrofsigmalevels': 50,   # number of sigma levels
        'iz': np.arange(1, 51),  # sigma levels
        'nstepsintrawave': 201,  # number of timesteps in which a wave is discretized for intra-wave transport
        'rhos': 2650,  # sediment density (kg/m3)
        'te': 15,      # temperature (degrees C)
        'calcritsand': 1,  # calibration coefficient for critical sand transport
        'calsand': 1,      # calibration coefficient for sand transport
        'calrefsand': 1,   # reference sand calibration coefficient
        'caleffmud': 1,    # effective mud calibration coefficient
        'calrefconc': 1,   # reference concentration calibration coefficient
        'calmix': 1,       # mixing calibration coefficient
        'calSVR': 1,       # Soulsby Van Rijn transport formula calibration
        'betamax': 1.5,    # maximum beta value for calibration
        'calbeta': 1,      # calibration for beta
        'keepextensiveinput': False, # Store all input, including potentially large arrays
        'keepextensivedata': True, # output will contain many intermediate parameters if True, only transports if False
        'keepwavesignal': False,
        'computewaverelated': True,  # compute wave-related bed and suspended load transport
        'compute_intrawave': True,   # compute intra-wave velocity and transport
        'compute_undertow': False,   # enable the computation of the effect of breaking waves and undertow on velocity and transport
        'gamma_s': 1.0,              # coefficient for wave-related suspended load transport
        'compute_stokes_return_flow': False,  # compute wave-related Stokes drift and return flow (not implemented!)
        'use_stokes': False,            # use Stokes drift to modify velocity profile
        'use_return_flow': False,       # use return flow to modify velocity profile
        'dampsuspension': False,        # damp suspension (if in river or estuary)
        'wss_Soulsby': False,           # use alternative equations for settling velocity from Soulsby 1997
        'Shields_Soulsby': False,       # use alternative equations for the Shields curve from Soulsby 1997
        'RC': np.nan,  # current-related roughness height
        'RW': np.nan,  # wave-related roughness height
        'aR': np.nan,  # reference height above bed
    }
    
    
    # Overwrite default kwargs options with any user specified arguments
    for key, value in kwargs.items():
        if key not in OPT.keys():
            raise ValueError(f"Unexpected argument: {key}")
        if key in OPT:
            OPT[key] = value
    
    
    # Prepare output structure (data)
    data = {}
    
    if OPT['keepextensiveinput']==True:
        data['OPT'] = OPT
    elif OPT['keepextensiveinput']==False:
        data['OPT'] = filter_opt(OPT, OPT['nrofsigmalevels'])
    
    # Ignore divide by zero warnings (comes up when there is no mixing layer)    
    np.seterr(divide='ignore')
    
    # Ensure all scalar values in OPT are converted to at least 1D arrays
    OPT = convert_scalars_to_arrays(OPT)
    
    # %%
    # LOAD VALUES FROM INPUT (data dictionary)
    #------------------------------------------------------------------------#    

    # Viscosity
    nu = (4e-5) / (20. + OPT['te'])  # Fluid viscosity (m2/s)
    
    # Sediment size classes
    dclay = np.array([0.000008])
    dsilt = np.array([0.000032])
    dsand = np.array([0.000062])
    dgravel = np.array([0.002])
    
    # Times and dt calculation
    Times = OPT['Times']  # times in days
    data['datenum'] = Times
    
    # Wave Conditions
    data['Hs'] = OPT['Hs']
    data['Tp'] = OPT['Tp']
    data['Hdirto'] = OPT['Hdirto']; Hdirto = data['Hdirto']
    
    """TO DO: the default inputs don't work as they are 1D, while a timeseries shaped like Times is required (low priority). Add some if statements with shape to make them so."""
    
    # Depth, bed level, and vertical profile
    zvel = OPT['zvel']
    d = OPT['d']
    
    # Salinity
    salt = OPT['salt']
    salmax = OPT['salmax'] # salinity threshold for full flocculation
    
    # Water density
    if OPT['salt'] is None:
        rhow = 1000
    elif len(OPT['salt'].shape)>1: # if salinity is given in shape (time, depth)
        cl = (np.mean(salt, axis=1) - 0.03) / 1.805  
        rhow = 1000. + 1.455 * cl - 0.0065 * (OPT['te'] - 4. + 0.4 * cl) ** 2 
    else: 
        cl = (salt - 0.03) / 1.805  # from TR2004
        rhow = 1000. + 1.455 * cl - 0.0065 * (OPT['te'] - 4. + 0.4 * cl) ** 2 
     
    data['rhow'] = rhow
        
    # Cohesive sediment factor (pclay)
    # From fortran code comment: pclay can be estimated pclay=1-((d50-dclay)/(dsand-dclay))**0.1
    pclay = OPT['pclay'] # Value between 0 and 1, fraction of sediment smaller than 8 micrometer
    
    # Sediment characteristics
    D10 = OPT['D10']           # 10th percentile grain size
    D50 = OPT['D50']           # Median grain size
    D90 = OPT['D90']           # 90th percentile grain size
    rhos = OPT['rhos']         # Sediment density (kg/m3)
    del_rho = (rhos - rhow) / rhow  # Relative density
    
    # Constants
    g = OPT['g']  # Gravity constant
    Kappa = 0.4   # von Karman constant
    
    # Levels
    nrofsigmalevels = int(OPT['nrofsigmalevels'])
    iz = OPT['iz']  # Sigma levels  
    
    # Calibration coefficients
    calrefsand = OPT['calrefsand']
    gamma_s = OPT['gamma_s']
    
    
    # Time steps
    t = np.arange(1, len(Times) + 1)  # time steps
    time = (Times[t - 1] - Times[t[0] - 1]) * 24 * 3600  # time in seconds  
    
    # %%
    # DEPTH-AVERAGED VELOCITY
    #------------------------------------------------------------------------#    
    
    """
    Note on vertical discretization: 
        Using profiles as input may be useful in cases where this is availabe as 3D model output or field data from an ADCP.
        However, the nummerical scheme for concentration does not perform well if the vertical resolution near the bottom is low.
        The program therefore interpolates an input velocity profile to have higher near-bottom resolution in the velocity profile section.
        The current method of this interpolation is linear, although alternative methods may be more suitable.
    """
    
    # Determine velocity input type   
    validate_velocity(OPT['Ur'], OPT['Vr'], OPT['U1'], OPT['V1'])
    

    # No depth-averaged values provided, so depth-averaged values will be computed from the profile
    if OPT['Ur'] is None and OPT['Vr'] is None:
        U1 = OPT['U1']
        V1 = OPT['V1']
        compute_velocity_profiles = False
        print('Velocity profiles are specified, depth-averaged velocity will be computed')
        
    # No profile provided, so depth-averaged values will be used to compute a profile later
    elif OPT['U1'] is None and OPT['V1'] is None:
        Ur = OPT['Ur']
        Vr = OPT['Vr']
        compute_velocity_profiles = True
        print('Depth-averaged velocity is specified, velocity profiles will be computed')
    
    
    # Velocity profiles as input - computue depth averaged values
    #---------------------------------------#
    if compute_velocity_profiles == False:      
        """
        Later in the script, zvel is still required to compute a new profile from the input U1 and V1, so some input of zvel is required.
        If left None, zvel is computed here assuming your input uses equidistant levels based on nrofsigmalevels.
        """
        
        # If no information is given on the vertical distribution of the profile, equidistance is assumed
        if zvel is None:
            Ur = np.nanmean(U1, axis=1) # Assuming input shape is [Times, z]
            Vr = np.nanmean(V1, axis=1)
            
            zvel = d[:,np.newaxis] * iz/nrofsigmalevels # Assuming equidistant velocity bins in user input velocity profile
        
        # If a vertical distribution is given, it will be taken into account
        elif zvel is not None:
            Ur = np.full_like(Times, np.nan, dtype=float)  # Initialize as NaN
            Vr = np.full_like(Times, np.nan, dtype=float)
            
            # Calculate depth-averaged velocities using zvel 
            for it in range(len(Times)):
                Ur[it] = np.trapz(U1[it, :], zvel[it, :]) / d[it]  # x-direction
                Vr[it] = np.trapz(V1[it, :], zvel[it, :]) / d[it]  # y-direction  
                                
        # Save velocity      
        data['Ur'] = Ur
        data['Vr'] = Vr
    #---------------------------------------#

        
    # %%
    # UNDERTOW
    #------------------------------------------------------------------------#
    if OPT['Undertow'] is None and OPT['compute_undertow'] == False:
        # Set to zero as the input is still required elsewhere
        Undertow = np.zeros_like(Ur)
        
    elif OPT['Undertow'] is not None and OPT['compute_undertow'] == False:
        # Set to user input value
        Undertow = OPT['Undertow']
        
    elif OPT['Undertow'] is None and OPT['compute_undertow'] == True:
        print('Computing undertow...')
        Hrms = data['Hs'] / (2)**0.5                       # Approximation of Hrms from significant wave height
        Undertow = -1* undertow(Hrms, d, OPT['T'])  # T -> regular wave period, not peak-period 
    
    # %%
    # WAVE AND VELOCITY PARAMTERS
    #------------------------------------------------------------------------#      
    
    # Wave and current direction with respect to Cartesian grid
    Hdirto = data['Hdirto']                                 # propagation direction of waves in degrees clockwise from y-axis/North
    Cdir = ( 90 - np.degrees(np.arctan2(Vr, Ur)) ) % 360    # current direction clockwise w.r.t. y-axis/North
    
    phi = (Cdir - Hdirto) % 360                             # angle between waves and currents, counterclockwise from current direction (VR1993 Appendix A)
    phi = 90 if Hdirto is None else phi                     # fill 90 degrees if Hdirto is not entered (approximate conditions on a beach)
    phi = OPT['phi'] if OPT['phi'] is not None else phi     # use user specified value if given
    phi = np.radians(phi)                                   # convert to radians

    # Magnitude of current-only flow velocity (Vr in FORTRAN code)
    flowmag = np.sqrt(Vr**2 + Ur**2) 
    
    # Dispersion calculation
    k = np.zeros_like(flowmag) * np.nan
    for i in range(len(k)):
        k[i] = disper(2 * np.pi / data['Tp'][i], d[i], flowmag[i], phi[i])  
    
    # Orbital motion
    abw = data['Hs'] / (2 * np.sinh(k * d))                   # peak wave orbital excursion
    wavelen = 2 * np.pi / k  # wave length
    tp1 = data['Tp'] / (1-( flowmag*data['Tp'] * np.cos(phi) )/ wavelen) # Wave-current interaction affects the peak period Tp   
    ubw = np.pi * data['Hs'] / (tp1 * np.sinh(k * d))  # peak wave orbital velocity
    
    """
    The disper function tries several methods to converge on a solution for k.
    However, if strong currents oppose the waves, no solution for k may exist.
    The original Fortran code has no solution for this and will fail on error.
    The solution applied below is to set wave parameters to zero. Some modifications
    are made to handle /0 cases later. In this way, current-related transport is
    still computed and NaN does not propagate.
    """
    
    # Wave number may return NaN if not converged, but this will propagate NaN's
    abw[np.where(np.isnan(abw))] = 0
    ubw[np.where(np.isnan(ubw))] = 0
    tp1[np.where(np.isnan(tp1))] = 0
    wavelen[np.where(np.isnan(wavelen))] = 0

    # Wave velocity skewness (Isobe-Horikawa modified by Grasmeijer)
    rr = -0.4 * data['Hs'] / d + 1.0
    umax = rr * 2 * ubw
    t1 = tp1 * (g / d) ** 0.5 # data['Tp'] changed to tp1
    u1 = umax / (g * d) ** 0.5
    a11 = -0.0049 * t1 ** 2 - 0.069 * t1 + 0.2911
    raIH = -5.25 - 6.1 * np.tanh(a11 * u1 - 1.76)
    raIH[raIH <= 0.5] = 0.5
    rmax = -2.5 * d / wavelen + 0.85
    rmax = np.clip(rmax, 0.62, 0.75)
    ubwfor = umax * (0.5 + (rmax-0.5) * np.tanh( (raIH-0.5) / (rmax-0.5) ))
    ubwback = umax - ubwfor
    
    """
    This would be the place to also implement the Boechat-Albernaz (2019) method as an alternative to the Isobe-Horikawa method
    """
    
    # Parameter for the wave-current angle (factors in to apparent roughness calculation)
    h2 = phi
    h2[phi > np.pi] = 2 * np.pi - phi[phi > np.pi]
    gamma = 0.8 + h2 - 0.3 * h2**2    
    
    # Parameter vrr represents total flow velocity, including currents and undertow (if present)
    if Undertow is not None:
        vrr = (flowmag**2 + Undertow**2 + 2 * flowmag * Undertow*np.cos(phi))**0.5
    else:
        vrr = flowmag       
        
    UBWr = (0.5 * ubwfor**3 + 0.5 * ubwback**3 )**(1/3) # representative peak orbital velocity for reference concentration
    uratio = UBWr / vrr
    uratio[uratio > 5] = 5
    
    """
    Note on Rmob: The mobility parameter does not vary with wave-current angle phi.
    Intuitively, this does not make sense, as phi affects the total bed shear stress for given flow and wave conditions.
    Waves and currents do interact in the TR2004 model, but not in the mobility parameter; Instead in the roughness (gamma parameter).
    """
    
    # Mobility parameter
    if Undertow is not None: # If undertow is not accounted for, the line below may throw a warning even though it is not activated        
        Uhulp = UBWr + abs(Undertow)  # Van Rijn's papers and Grasmeijer only use UBwr and no Undertow, but in the TR2004 fortran code undertow it is also taken into account
    else:
        Uhulp = UBWr                # Magnitude of wave-related flow velocity
     
    Uwc = np.sqrt(Uhulp**2 + flowmag**2)            # Magnitude of wave+current flow velocity
    RMob = Uwc ** 2 / (del_rho * g * D50)     # Dimensionless mobility parameter (greek letter Psi in VR2007)     

    # %%
    # BED SLOPE
    #------------------------------------------------------------------------# 
    
    # Bed slope factors in to bedload transport by modifying the direction of transport
    
    # Bed slope angles
    Sx = OPT['Sx'] # in the cartesian x-direction
    Sy = OPT['Sy'] # in the cartesian y-direction
    tanif = 0.6    # tangens of angle of repose
    
    if Sx is None and Sy is None:
        tanbx = np.zeros_like(Ur)   # Bed slope in the current direction
        tanby = np.zeros_like(Ur)   # Bed slope normal to the current direction
        # bs = 0                    # local bed slope ( not used )
    
    elif Sx is not None and Sy is not None:
        bx, by = bedslope_bx_by(Ur, Vr, Cdir, Sx, Sy)
        tanbx, tanby = tanbx_tanby(bx, by)
        # bs = np.sqrt(tanbx ** 2 + tanby ** 2) 
    
    # %%
    # PARTICLE PARAMETERS
    """
    VR2007 Part I: ... a constant bed-load transport can be obtained by introducing a silt factor fsilt=dsand /d50 
    This latter approach will herein be tentatively used for the silt range < 62 m in the absence of 
    field data. The precise value of the silt factor is to be determined later by future research, 
    when field data sets become available.
    """  
    #------------------------------------------------------------------------#
    
    # Dimensionless particle size parameter
    Dstar = D50 * (del_rho * g / nu / nu) ** (1 / 3)  
    
    # Suspended particle diameter (Dsus) (see VR2007 Part II)
    Dsus = (1 + 0.0006 * (D50 / D10 - 1.0) * (RMob - 550)) * D50
    Dsus[RMob >= 550.0] = D50 # Missing condition D50>dsilt    
    Dsus[Dsus <= 0.5 * (D10 + D50)] = 0.5 * (D10 + D50)
    Dsus[Dsus <= 0.5 * dsilt] = 0.5 * dsilt
    # Dsus[D50 < dsilt] = D50[D50 < dsilt] # Present in VR2007 Part II but not in Fortran code
    
    # Cohesion factors (VR2007 Part I: "which expresses the effect of a gradually decreasing megaripple roughness for very fine sediment beds")
    fch2 = D50 / (1.5 * dsand)
    fch2 = np.clip(fch2, 0.3, 1)  # Ensure it's between 0.3 and 1
    
    fsilt = dsand / D50    # Silt factor 
    fsilt[fsilt<=1] =  1    # Ensure it's at least 1
    
    # Coarse particle factor (similar to fch2 but for ripples and coarse particles)
    fcoarse = (0.25 * dgravel / D50)**1.5
    fcoarse[fcoarse >= 1] = 1
    
    """TO DO: 
        -Validate implementation of Soulsby fall velocity
    """
    # Fall velocity of suspended sediment
    wss = np.full_like(d, np.nan)
    dshh = 0.01 * g * del_rho * Dsus**3 / nu / nu
    
    # Identifying small, medium, and large particles
    idsmall = Dsus <= 1.5 * dsand
    idmedium = (Dsus > 1.5 * dsand) & (Dsus < 0.5 * dgravel)
    idlarge = Dsus >= 0.5 * dgravel
    
    # Calculating fall velocities for different particle sizes
    wss[idsmall] = (del_rho[idsmall] * g * Dsus[idsmall]**2) / (18 * nu)
    wss[idmedium] = (10 * nu / Dsus[idmedium]) * ((1 + dshh[idmedium])**0.5 - 1)
    wss[idlarge] = 1.1 * (del_rho[idlarge] * g * Dsus[idlarge])**0.5
    
    # Fall velocity of bed material
    if OPT['wss_Soulsby']==True:
        # Souslby (1997) method of fall velocity (smooth)
        wss = fallVelocitySoulsby(Dstar, D50, nu)
    else:
        # Van Rijn method of fall velocity (stepped conditions) 
        wsb = np.full_like(d, np.nan)
        d50h = 0.01 * g * del_rho * D50**3 / nu / nu
        
        # Identifying small, medium, and large particles
        idsmall = D50*np.ones_like(d) <= 1.5 * dsand
        idmedium = (D50*np.ones_like(d) > 1.5 * dsand) & (D50*np.ones_like(d) < 0.5 * dgravel)
        idlarge = D50*np.ones_like(d) >= 0.5 * dgravel
        
        # Calculating fall velocities for different particle sizes
        wsb[idsmall] = (del_rho[idsmall] * g * D50**2) / (18 * nu)
        wsb[idmedium] = (10 * nu / D50) * ((1 + d50h[idmedium])**0.5 - 1)
        wsb[idlarge] = 1.1 * (del_rho[idlarge] * g * D50)**0.5


    # %%    
    # BEDFORM ROUGHNESS
    """
    It does not make intuitive sense that bedforms instantly adapt to flow conditions.
    Brakenhoff et al. (2020) implemented a relaxation time. This could be one solution.
    Applying a constant height for bedfroms is not advised, as ripples may be washed away during storms.
    Including ripples when they are not actually present leads to large overestimation of sediment transport.
        
    If you operate this model on small timesteps, then implementing a relaxation time for bedform adaptaion
    following Brakenhoff et al. (2020) may be a good solution (not implemented here).       
    """
    #------------------------------------------------------------------------#    
    # Current-related roughness due to ripples
    print('computing current-related roughness due to ripples...')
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
    print('computing current-related roughness due to megaripples...')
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
    
    # Current-related roughness due to dunes (not implemented)
    RCd = np.zeros_like(RMob)
    
    # Wave-related roughness due to ripples
    print('computing wave-related roughness due to ripples...')
    RWr = np.zeros_like(RMob)
    RWr[i_50] = 150 * fcoarse * D50
    RWr[i_50_250] = (-0.65 * RMob[i_50_250] + 182.5) * fcoarse * D50
    RWr[i_250] = 20 * fcoarse * D50
    if D50 <= dsilt:
        RWr = 20 * dsilt * np.ones_like(RMob)
    RWr[RWr >= 0.1] = 0.1
    
    # %%
    # TOTAL ROUGHNESS AND REFERENCE HEIGHT
    #------------------------------------------------------------------------#        
    # Sum all roughness values 
    if np.all(np.isnan(OPT['RC'])):
        RC = np.sqrt(RCr**2 + RCmr**2 + RCd**2)
    else:
        RC = OPT['RC']
    if np.all(np.isnan(OPT['RW'])):
        RW = RWr
    else:
        RW = OPT['RW']
    
    RC[RC < 0.001] = 0.001
    
    # Current-related friction factors (TR2004)
    CC = 18 * np.log10(12 * d / RC)             # Chézy coefficient
    # CC1 = 18 * np.log10(12 * d / D90)         # Grain related Chezy (not used), as seen in VR1993 but based on 1*D90 instead of 3*D90 (as stated in VR2007 Part II)
    FC = 0.24 * np.log10(12 * d / RC)**(-2.0)   # friction factor (VR1993)
    FC1 = 0.24 * np.log10(12 * d / D90)**(-2.0) # Grain related friction factor. Again, based on 1*D90 instead of 3*D90
        
    # Apparent roughness    
    RA = np.exp(gamma * uratio) * RC        # Apparent roughness (RA)
    RA[RA > 10*RC] = 10*RC[RA > 10*RC]      # VR2007 Part I: the ratio RA/RC has a max value of 10
    RA[RA > 0.5*d] = 0.5*d[RA > 0.5*d]      # Limit apparent roughness to half the water depth
    
    # Reference height
    aa1 = 0.5 * RCr
    aa2 = 0.5 * RWr
    
    # Compute aR if it is not already specified in OPT. The assumption is made that if there are any NaNs, aR should be computed here (via np.any)
    if np.any(np.isnan(OPT['aR'])):
        aR = np.maximum(aa1, aa2)
        aR[aR <= 0.01] = 0.01
        aR[aR <= RC / 30] = RC[aR <= RC / 30] / 30 + np.maximum(aa1[aR <= RC / 30], aa2[aR <= RC / 30])
    else:
        aR = OPT['aR']
    
    # %%
    # MIXING LAYER THICKNESS
    #------------------------------------------------------------------------# 
    """Note on wave boundary and mixing layer thickness:
        If there are no waves, there is no wave boundary layer, but still a wave mixing layer thickness DELm, because
        DELm is a critical input in many parts of the model, so it must have a nonzero value, even if there are no waves.
        The Fortran code and this code uses two similar variables, DELm (wave mixing layer) and DS (sediment mixing layer).
        
        I'm not sure what the physical difference is between the wave mixing layer (DELm) and sediment mixing layer (DS).
    """

    DELm = np.zeros_like(RMob) # wave mixing layer thickness
    DELw = np.zeros_like(RMob) # wave boundary layer thickness
    
    if OPT['computewaverelated']:
        
        # abw = peak orbital excursion, zero if there are no waves
        DELw[abw > 0] = 0.36 * abw[abw > 0] * (abw[abw > 0] / RW[abw > 0]) ** (-0.25) # VR2007 Part II
        
        # Mixing layer thickness is computed differently than stated in VR2007 Part II
        DELm[abw > 0] = 2 * DELw[abw > 0]   
        
    DELm = np.maximum(DELm, RC)
    DELm[DELm <= RA / 29.9] = RA[DELm <= RA / 29.9] / 29.9
    DELm[DELm >= 0.2] = 0.2
    DELm[DELm <= 0.05] = 0.05
    
    # %%
    # VELOCITY PROFILE    
    #-------------------------------------------------------------------------#
    print('making velocity profiles...')
    
    # Add new keys to the data dictionary, each with NaN-filled arrays
    if OPT['keepextensivedata']:        
        new_keys = ['z', 'Uz', 'Vz', 'U1', 'V1', 'Salz'] #, 'Ureturn', 'Ureturnx', 'Ureturny', 'Ustokes', 'Ustokesx', 'Ustokesy']
        for key in new_keys:
            data[key] = np.full((len(Times), nrofsigmalevels), np.nan)
    
    # Wave profile ----------------------------------------#
    if Undertow is not None:
        Uw = Undertow
        output = MakeVelProfWaves(Uw, Hdirto, d, aR, DELm, RC, RA, nrofsigmalevels, Times) # convert phi back to degrees to work with function
        Uw1 = output['UWxz']  # undertow profile in the x-direction
        Vw1 = output['UWyz']  # undertow profile in the y-direction
        UWz = output['UWz']   # undertow profile in the wave propagation direction
        fac1 = output['fac1'] # parameter used again to compute velocity at aR
        # zvel = output['zvel'] # should be identical to the one computed by the current profile function
        
        if OPT['keepextensivedata']:
            data['Uw1'] = Uw1
            data['Vw1'] = Vw1
            data['UWz'] = UWz
        del(output)
    #-------------------------------------------------------#
    
    
    # Current profile - computed inside model --------------#
    if compute_velocity_profiles == True:
        output = MakeVelProfCurrents(Ur, Vr, d, aR, DELm, RC, RA, nrofsigmalevels, Times)
        U1 = output['Uz']       # current velocity profile in the x-direction
        V1 = output['Vz']       # current velocity profile in the y-direction
        UCz = output['UCz']     # current velocity profile in the current direction
        zvel = output['zvel']   # Elevation above the bed of profile points
        del(output)
                    
        # Combined velocity profile due to currents and undertow
        if Undertow is not None:
            Uz = U1 + Uw1
            Vz = V1 + Vw1
        else:
            Uz = U1
            Vz = V1

        # Save output if profiles were computed from depth-averaged velocity
        if OPT['keepextensivedata']:
            data['U1'] = U1
            data['V1'] = V1
            data['zvel'] = zvel
            data['z'] = zvel
            data['Uz'] = Uz
            data['Vz'] = Vz
            data['Salz'] = salt
    #-------------------------------------------------------#
    
    
    # Current profile - supplied as input ------------------#
    elif compute_velocity_profiles == False:
        
        """       
        Input velocity profile will be interpolated to a z-log discretization. 
        Without this step, the concentration profile can't be accurately resolved do to high dz near the bottom.
        The number of layers is determined by setting nrofsigmalevels.
        """
        
        # Initialize new current velocity profiles for logarithmic z-grid
        U1_new = np.full((len(Times), nrofsigmalevels), np.nan)
        V1_new = np.full((len(Times), nrofsigmalevels), np.nan)
        salt_new = np.full((len(Times), nrofsigmalevels), np.nan)
        
        # Set lowest point in profile at reference height aR        
        data['z'][:, 0] = aR
        
        for it in range(len(Times)):
            data['z'][it, 1:] = aR[it] * (d[it] / aR[it]) ** (iz[:-1] / (len(iz) - 1))
            
            # Create interpolation functions with linear extrapolation
            interp_Uz = interp1d(zvel[it, :], U1[it, :], kind='linear', fill_value="extrapolate")
            interp_Vz = interp1d(zvel[it, :], V1[it, :], kind='linear', fill_value="extrapolate")
            interp_Salz = interp1d(zvel[it, :], salt[it, :], kind='linear', fill_value="extrapolate")
            
            # Apply interpolations
            U1_new[it, :] = interp_Uz(data['z'][it, :])
            V1_new[it, :] = interp_Vz(data['z'][it, :])
            salt_new[it, :] = interp_Salz(data['z'][it, :])#[None,:]
                        
            if OPT['keepextensivedata']:
                data['U1'][it, :] = U1_new
                data['V1'][it, :] = V1_new
                data['Salz'][it, :] = salt_new
         
            
        # Combined velocity profile due to currents and undertow
        if Undertow is not None:
            Uz = U1_new + Uw1
            Vz = V1_new + Vw1
        
        if OPT['keepextensivedata']:
            data['zvel'] = zvel
            data['Uz'] = Uz
            data['Vz'] = Vz
        
        
        zvel = data['z'] # Overwrite zvel with new interpolated profile, to be used for concentration computation
        salt = salt_new  # Overwrite salt
    #-------------------------------------------------------#

   
    """I left out stokes returnflow here because I haven't added the stokes return funciton yet
        TO DO: translate the stokes return flow function to python"""
    
    # %%
    # FRICTION
    #-------------------------------------------------------------------------#
    
    # Friction velocity due to currents
    UST = np.sqrt(g) * np.abs(vrr) / CC # CC is Chézy, computed earlier

    # Wave friction factor (Van Rijn 1993)
    fw = np.exp(-6 + 5.2 * (abw / RW) ** -0.19)               
    fw = np.minimum(fw, 0.3)
    
    # Deactivated this code because it is not used except to store ustarcw for output
    # tauw = 0.25 * rhow * fw * ubw ** 2          # Bed shear stress due to waves
    # ustarw = np.sqrt(tauw / rhow)               # Wave-related friction velocity
    # ustarcw = np.sqrt(UST ** 2 + ustarw ** 2)   # Friction velocity due to combined waves and currents
    # data['ustarcw'] = ustarcw                   
    
    
    # Friction factor due to combined waves and currents       
    profact = ((-1 + np.log(30 * d / RC)) / np.log(30 * aR / RC)) ** 2
    acw = np.abs(vrr) / (np.abs(ubw) + np.abs(vrr))
    fc1i = 0.24 * np.log10(12 * d / D90) **(-2) # Grasmeijer uses D50 here and...
    fc11 = 0.25 * fc1i * profact
    fw1ii = abw / D90                           # here. Fortran output suggests D90 although the code appears to use D50 (different versions?)
    fw1ii[fw1ii > 0] = fw1ii[fw1ii > 0] ** -0.19
    fw1i = np.exp(-6 + 5.2 * fw1ii)
    fw1i[fw1i > 0.05] = 0.05
    fcw1 = acw * fc11 + (1 - acw) * fw1i
    
    # Note: The Fortran code includes two more fcw methods but they are commented out.
    
    # Breaking index gamma with a min value of 1, larger than 1 where breaking occurs
    gambr = np.ones_like(data['Hs'])
    ibr = data['Hs'] / d > 0.4 
    gambr[ibr] = 1 + ((data['Hs'][ibr] / d[ibr]) - 0.4) ** 0.5  
    
    # Sediment mixing layer thickness  
    DS = 2 * gambr * DELw  # (δ_s) effective near-bed sediment mixing layer (VR2007 Part II Eq.3b)
    DS[DS < 0.05] = 0.05
    DS[DS >= 0.2] = 0.2
    
    """
    According to VR1993 30*DELm is used here instead of 90*DELw. The 2007 papers do not give this alternative formula.
    """
    # Wave-current interaction factor (Van Rijn 1993, Appendix A, Step 9)
    term1 = (np.log(30 * DELm / RA) / np.log(30 * DELm / RC)) ** 2
    term2 = ((-1 + np.log(30 * d / RC)) / (-1 + np.log(30 * d / RA))) ** 2
    alfacw = term1 * term2
    alfacw[alfacw < 0] = 0
    alfacw[alfacw > 1] = 1
    
    
    # %%
    # BOTTOM STRESS
    #-------------------------------------------------------------------------#
    mu_c = FC1 / FC         # Current-related efficiency factor
    mu_c[mu_c > 1] = 1
    mu_w = 0.7 / Dstar      # Wave-related efficiency factor
    mu_w[Dstar >= 5] = 0.14
    mu_w[Dstar <= 2] = 0.35    
    
    # Packing and cohesion factors for critical shear stress - VR2007 Part I
    cmaxs = 0.65 # maximum bed (/gelling) concentration of pure sand
    cmax = (D50 / dsand) * cmaxs # actual bed concentration
    cmax[cmax <= 0.05] = 0.05
    cmax[cmax >= cmaxs] = cmaxs
    
    fpack = cmax / cmaxs # packing factor for taucr
    fpack[fpack > 1] = 1
    
    fch1 = (dsand / D50) ** 1.5 # concentration damping factor
    fch1[fch1 < 1] = 1
    
    fclay = np.ones_like(pclay) # cohesion factor for taucr
    fclay[pclay >= 0] = (1 + pclay) ** 3
    fclay[fclay >= 2] = 2
    
    # Boundary ranges for ThetaCR computation
    iDstar00 = Dstar <= 4
    iDstar01 = (Dstar > 4) & (Dstar <= 10)
    iDstar02 = (Dstar > 10) & (Dstar <= 20)
    iDstar03 = (Dstar > 20) & (Dstar <= 150)
    iDstar04 = Dstar > 150
    
    "TO DO: check effect of different Shields curve"
    
    if OPT['Shields_Soulsby'] == True:
        ThetaCR = ShieldsCurveSoulsby(Dstar)
    
    else:
        # Initialize ThetaCR with the same shape as Dstar
        ThetaCR = np.zeros_like(Dstar)
        # Shield's curve according to Van Rijn      
        ThetaCR[iDstar00] = 0.115 / (Dstar[iDstar00]) ** 0.5     # VR2007 Part I Eq.2a / VR1993
        ThetaCR[iDstar01] = 0.14 * Dstar[iDstar01] ** (-0.64)    # VR2007 Part I Eq.2b / VR1993
        ThetaCR[iDstar02] = 0.04 * Dstar[iDstar02] ** (-0.1)     # VR1993
        ThetaCR[iDstar03] = 0.013 * Dstar[iDstar03] ** (0.29)    # VR1993
        ThetaCR[iDstar04] = 0.055                                # VR1993
    
    # Critical bed shear stress
    FCR = 1  # correction factor for critical bed shear stress
    taucr = FCR * fpack * fch1 * fclay * (rhos - rhow) * g * D50 * ThetaCR # VR2007 Part I Eq.3a
    
    tauc = 0.125 * rhow * FC * vrr * vrr
    tauw = 0.25 * rhow * fw * UBWr * UBWr
    
    # Dimensionless bed-shear stress parameter Tc and Tcw 
    # The approach is different from VR1993 and not outlined in VR2007. Some unused code disabled
    
    # Not used:
    # tauce = mu_c * tauc      
    # Tc = (tauce - taucr) / taucr
    # Tc = np.maximum(0.0001, Tc) 
    
    # Total bed shear stress (only used in computation of CA)
    tauCEF = mu_c * alfacw * tauc 
    tauWEF = mu_w * tauw           
    tauCWE = tauCEF + tauWEF    
    RRR1 = 0.8 + 0.2 * ((tauCWE / taucr - 0.8) / 1.2) # Parameter not present in VR1993
    RRR1[RRR1 <= 0.8] = 0.8
    RRR1[RRR1 >= 1] = 1    
    Tcw = (tauCWE - RRR1 * taucr) / taucr
    Tcw = np.maximum(0.0001, Tcw)    
    # Thetacw = tauCWE / ((rhos - rhow) * g * D50)     # not used   
    
    # %%
    # CONCENTRATION PROFILE AND MIXING
    #-------------------------------------------------------------------------#
        
    # Reference concentration (VR2007 Part II, Eq.5)
    CA = calrefsand * 0.015 * fsilt * (1 - pclay) * D50 / aR * Dstar ** (-0.3) * Tcw ** 1.5
    CA = np.minimum(CA, 0.05)
    data['CA'] = CA # (m3/m3)
    
    # Mixing, concentrations, and suspended transport from TR2004  
    beta = 1 + 2 * (wss/ UST) ** 2  # Larger beta gives larger concentrations
    beta[beta >= OPT['betamax']] = OPT['betamax']

    USTW = (tauw / rhow)**0.5
    betaw = 1 + 2 * (wss / USTW) ** 2  # Larger beta gives larger concentrations 
    betaw[betaw >= OPT['betamax']] = OPT['betamax']
           
    Fdamp = np.sqrt(250 / RMob)
    Fdamp[Fdamp >= 1] = 1
    Fdamp[Fdamp <= 0.1] = 0.1
    
    # Mixing coefficients (m2/s) - VR2007 Part II
    EBW = 0.018 * Fdamp * betaw * gambr * DS * UBWr     # Wave-related near bed mixing
    EMAXW = 0.035 * gambr * d * data['Hs'] / data['Tp'] # Wave-related sediment mixing coefficient in the upper half of the water column
    EMAXW[data['Tp'] < 1] = 0
    EMAXW[EMAXW <= EBW] = EBW[EMAXW <= EBW]
    EMAXW[EMAXW >= 0.05] = 0.05
    EMAXC = 0.25 * Kappa * UST * d * beta
                   
    # Initialize concentration profile
    c_profile = np.full_like(zvel, np.nan)
    c_profile[:,0] = CA                   # Starting concentration (kg/m3)
    dz = np.diff(zvel, axis=1)            # Compute depth differences along the depth axis
    c0 = 0.65                             # Gelifluction concentration aka maximum bed concentration

    # Compute mixing profiles
    ESW, ESC = mixingCoeffs(DS, d, EBW, EMAXW, EMAXC, zvel)  # Mixing - function in separate file mixingCoeffs.py
    
    # Combined mixing coefficient profile
    ES = np.sqrt(ESW**2 + ESC**2)
    
    # Numerical integration loop over depth
    for i in range(1, nrofsigmalevels):
            c1 = c_profile[:,i-1]
            
            # Compute damping effect due to fine sediment
            fi = fch2 * (1 + ( (c1/c0)**0.8 ) - ( 2.0 * (c1/c0)**0.4) )
            fi = np.maximum(fi, 0.01)
            
            # Compute hindered settling effect
            fhs = (1 - 0.65 * c1 / cmax) ** 5
            fhs = np.maximum(fhs, 0.01)
            
            # Compute flocculation factor ffloc0 (VR2007 Part II Eq. 12)
            alpha_floc = np.maximum((dsand / D50) - 1, 0)
            alpha_floc = np.minimum(alpha_floc, 3.0)
            
            Fhulp = 4.0 + np.log10(2 * c1 / cmax)
            Fhulp = np.maximum(Fhulp, 1)
            
            ffloc0 = Fhulp**alpha_floc        
            ffloc0 = np.clip(ffloc0, 1, 10) # Bounds [1 <= ffloc0 <= 10]
            
            # Effect of salinity on flocculation
            sa = salt[:,i] # salinity at z
            ffloc = np.zeros_like(ffloc0)        
            ffloc[sa < salmax] = (ffloc0[sa < salmax] - 1) * sa[sa < salmax] / salmax + 1
            ffloc[sa >= salmax] = ffloc0[sa >= salmax]       
            ffloc = np.maximum(ffloc, 1.0)

            """
            Due to the variable dz and changes in vertical mixing, a simple equation for dc/dz like:
                
                dc/dz = -wss * c_profile[:,i-1] * fhs * ffloc / (ES[:,i] * fi)
            
            will make an error in the order Δz. Because dz increases towards the surface, and c[i-1]
            determines c[i], the total error increases towards the surface.
            Here, a predictor-corrector step is used to reduce the global error to the order Δz^2.
            The original Fortran code instead increased the amount of vertical steps, which then
            requires interpolation back to the velocity profile and is computationally inefficient. 
            
            The mixing profile ES(z) has a defined shape for the mixing layer, up to half depth, and above half depth.
            Because there is not always a z at precisely these heights, the profile deviates slightly from its
            defined form. For this reason, applying Simpson's rule (local 4th order accurate) to approximate ES yields 
            better results than just taking ES(z[i]). 
            """
            
            # Predictor-corrector scheme
            #-------------------------------------------------------------#
       
            if i <nrofsigmalevels-1:
                # Effective ES for predictor (Simpson's rule)               
                ES_eff = (ES[:,i-1] + 4 * ES[:,i] + ES[:,i+1]) / 6
                
            # Can't go to ES[:,i+1] at the surface                         
            elif i == nrofsigmalevels-1:
                # Effective ES for predictor (Trapezoidal rule)               
                ES_eff = (ES[:,i-1] + ES[:,i]) / 2
            
            # Constants
            K = -wss * fhs * ffloc / fi 
             
            # Predictor step using ES_eff
            dcdz_pred = K * c_profile[:,i-1] / ES_eff
            c_pred = c_profile[:,i-1] + dcdz_pred * dz[:,i-1]
            
            c_pred = np.maximum(c_pred, 0) # Ensure non-negative values, this essential for numerical stability

            # Corrector step: trapezoidal average of right hand side of equation
            dcdz = K * (c_profile[:,i-1] / ES[:,i-1]  +  c_pred / ES[:,i]) / 2 
            c_corrected = c_profile[:,i-1] + dcdz * dz[:,i-1]
            
            c_profile[:,i] = np.maximum(c_corrected, 0)  # Ensure non-negative values
            #-------------------------------------------------------------#

    
    if OPT['keepextensivedata']:
        data['csand'] = c_profile*rhos # mass concentration profile (kg/m3)
    data['csandref'] = CA * rhos # data['csand'][:, 0] # CA in kg/m3
    data['zref'] = zvel[:, 0]

    # %%
    # SUSPENDED SAND TRANSPORT
    #-------------------------------------------------------------------------#   
    # Sand transport calculations
    data['qs_sandx'] = Uz * c_profile * rhos # (kg/m2/s)
    data['qs_sandy'] = Vz * c_profile * rhos # (kg/m2/s)
    
    # Convert NaN (location is dry) values to 0 
    data['qs_sandx'][np.isnan(data['qs_sandx'])] = 0            
    data['qs_sandy'][np.isnan(data['qs_sandy'])] = 0
    
    # No suspended transport in lowest z-level -> that's bedload
    data['qs_sandx'][:, 0] = 0
    data['qs_sandy'][:, 0] = 0
    
    # Depth-integrated suspended sand transport         
    data['qs_sandx_dint'] = np.trapz(data['qs_sandx'], zvel, axis=1)
    data['qs_sandy_dint'] = np.trapz(data['qs_sandy'], zvel, axis=1)    
    
    # %%
    # VELOCITY AT REFERENCE HEIGHT AND WAVE-STREAMING VELOCITY
    #-------------------------------------------------------------------------#
        
    # Velocity at top of effective fluid mixing layer
    hulp30 = -1 + np.log(30 * d / RA)
    UDELc = flowmag * np.log(30 * DELm / RA) / hulp30
    UDELw = Undertow * np.log(30 * DELm / RA) / hulp30
    
    data['UDELc'] = UDELc
    data['UDELw'] = UDELw
    
    # Velocity magnutude at reference level aR
    UCaR = UDELc * np.log(30 * aR / RC) / np.log(30 * DELm / RC)        # UCaR is called VRa in fortran 
    UCaR[DELm <= RA / 30] = 0

    UWaR = UDELw * np.log(30 * aR / RC) / np.log(30 * DELm / RC) * fac1 # URa in fortran (there defined as wave-only)
    UWaR[DELm <= RA / 30] = 0  
    
    # Streaming at the edge of the wave-boundary layer
    uspar = ((ubwfor + ubwback) / 2) ** 2 / (wavelen / tp1) 
    RRR = tp1 * ((ubwfor + ubwback) / 2 / (2 * np.pi)) / RW 
    ub = np.zeros_like(RMob)
    iRRR_1 = RRR <= 1
    iRRR_1_100 = (RRR > 1) & (RRR <= 100)
    iRRR_100 = RRR > 100
    ub[iRRR_1] = -1.0 * uspar[iRRR_1]
    ub[iRRR_1_100] = (-1 + 0.875 * np.log10(RRR[iRRR_1_100])) * uspar[iRRR_1_100]
    ub[iRRR_100] = 0.75 * uspar[iRRR_100]
    
    ubx = ub * np.sin(np.radians(Hdirto))
    uby = ub * np.cos(np.radians(Hdirto))
    
    """
    From Fortran comments: ubtot is current velocity near bed in wave direction; 
    ubtot is positive in wave dir. and negative against wave dir.
    """
    
    # Total near-bed velocity due to waves, including streaming (positive) and undertow (negative in the wave direction)
    ubtotx = ubx + UWaR * np.sin(np.radians(Hdirto)) # streaming + undertow in x direction
    ubtoty = uby + UWaR * np.cos(np.radians(Hdirto)) # streaming + undertow in y direction
    
    # %%
    # BEDLOAD TRANSPORT
    #-------------------------------------------------------------------------#    
    
    # initialize arrays
    data['qb_sandx'] = np.zeros_like(RMob)
    data['qb_sandy'] = np.zeros_like(RMob)

    if OPT['compute_intrawave'] == False:
       
        """New code compute sand bedload without intrawave
        Changelog:
            -Ported over some of the lines from the intrawave
            -Removed any intra-wave time component features
            -Renamed variables to remove reference to intrawave timestepping
        TO DO:
            -Verify that if there are no waves, this outputs the same as the next section would
            -Check if there are synonymous variables with code above, if so: merge
            -Validate that this implementation actually makes sense outside the intrawave section"""
                  
        # Total mean currents from wave-induced streaming and undertow (ubtot) and main currents (UCaR)
        ux = ubtotx + UCaR * np.sin(np.radians(Cdir))
        uy = ubtoty + UCaR * np.cos(np.radians(Cdir))
        
        uvec = np.sqrt(ux**2 + uy**2)
        
        # Bottom stress with fcw method01
        tau = 0.5 * rhow * fcw1 * uvec**2
        T = (tau - taucr) / taucr
        T[T < 0.0001] = 0.0001
        ustar = np.sqrt(tau / rhow)
        
        # Transport
        sb = 0.5 * fsilt * (1 - pclay) * D50 * rhos * ustar * T / (Dstar)**0.3
        qb_sandx = ux / uvec * sb
        qb_sandy = uy / uvec * sb
        
        # Convert NaN (location is dry) values to 0 
        qb_sandx[np.isnan(qb_sandx)] = 0            
        qb_sandy[np.isnan(qb_sandy)] = 0
        
        data['qb_sandx'] = qb_sandx  # bedload transport in x direction
        data['qb_sandy'] = qb_sandy  # bedload transport in y direction
        data['T'] = T
        
    
    # %%
    # INTRA-WAVE VELOCITY AND BEDLOAD TRANSPORT
    #-------------------------------------------------------------------------#
    if OPT['compute_intrawave']:

        nstepsintrawave = OPT['nstepsintrawave'].astype('int')[0]
        
        # Initialize wave signal; Discretized in [nstepsintrawave] steps
        udtx = np.zeros((len(RMob), nstepsintrawave))  
        udty = np.zeros((len(RMob), nstepsintrawave))
        wavetime = np.zeros((len(RMob), nstepsintrawave))
        
        if OPT['keepextensivedata']:
            data['TT'] = np.zeros((len(RMob), nstepsintrawave))
            data['qb_tsandx'] = np.zeros((len(RMob), nstepsintrawave))
            data['qb_tsandy'] = np.zeros((len(RMob), nstepsintrawave))
            data['uxt'] = np.zeros((len(RMob), nstepsintrawave))
            data['uyt'] = np.zeros((len(RMob), nstepsintrawave))
            data['tau1t'] = np.zeros((len(RMob), nstepsintrawave))
        
        # Lengths of the forward and backward motion parts of the wave period
        tfor = ubwback / (ubwfor + ubwback) * tp1 
        tback = tp1 - tfor        
        
        # Loop over time -> Can probably be vectorized for faster performance
        for it in range(len(RMob)):

            # Compute intra-wave orbital velocity signals. Each tidal timestep gets an intrawave signal, computed by the function below
            udtx[it, :], udty[it, :], wavetime[it, :] = MakeWaveVeloSignal(ubwfor[it], ubwback[it], tfor[it], tback[it], tp1[it], Hdirto[it], nstepsintrawave)
            
            # Total intra-wave velocity including orbital motion (udt) and mean currents from wave-induced streaming and undertow (ubtot) and main currents (UCaR)
            uxt = udtx[it, :] + ubtotx[it] + UCaR[it] * np.sin(np.radians(Cdir[it]))
            uyt = udty[it, :] + ubtoty[it] + UCaR[it] * np.cos(np.radians(Cdir[it]))
            
            # Intra-wave velocity vector
            utvec = np.sqrt(uxt**2 + uyt**2)
            
            # Bedslope            
            BSLS=(tanbx[it]*uxt / abs(utvec)) + (tanby[it]*uyt/abs(utvec))
            BSLN=(tanbx[it]*uyt / abs(utvec)) + (tanby[it]*uxt/abs(utvec))
            fsl1 = 1./(1. - BSLS/tanif)
            # fsl1=Bagnold factor; can be better applied after time-averaging of bed load (see below fsl3)
            # BSLS and BSLN are positive for downsloping beds
            # fsl1=1./(1.+bsls/tanif)if BSLS is defined to be negative for downsloping bed
            angleB = np.arctan(BSLS)
            angleG = np.arctan(BSLN)
            angleP = np.arctan(tanif) 
            fsl2 = (1-angleB/angleP)**0.75*(1-angleG/angleP)**0.37
            # fsl2 = np.sin(np.arcatan(tanif) + np.arctan(BSLS))/ np.sin(np.arcatan(tanif)) # Alternative line in fortran
            # BSLS is the tangens of the slope in direction of velocity vecor (s-direction)
            
            print(taucr.shape)
            print(taucr[it].shape)
            print(fsl2.shape)
            print(fsl2)
            print(fsl1)
            
            # Effect of bedslope on critical shear stress
            taucr[it] = taucr[it] * fsl2
            
            # bedload transport with fcw method01                        
            tau1t = 0.5 * rhow[it] * fcw1[it] * utvec**2            
            
            # TT method from Fortran
            RRR2=0.8+0.2*((tau1t/taucr[it]-0.8)/1.2)
            RRR2[RRR2<=0.8] = 0.8
            RRR2[RRR2>=1.0] = 1.0   
            Rlamda=(D50/D50)**0.25 # Includes median of fractions in Fortran if fractions are present
            TT= Rlamda * (tau1t-RRR2*taucr[it]) / taucr[it]
            
            # TT = (tau1t - taucr[it]) / taucr[it] # Simpler method yields differences near certain thresholds
            TT[TT < 0.0001] = 0.0001
            uster1t = np.sqrt(tau1t / rhow[it])
            
            sbt = 0.5 * fsilt * (1. - pclay) * fsl1 * D50 * rhos * uster1t * TT**1 / (Dstar[it])**0.3
            qb_tsandx = uxt / utvec * sbt
            qb_tsandy = uyt / utvec * sbt
     
            # Convert NaN (location is dry) values to 0 
            qb_tsandx[np.isnan(qb_tsandx)] = 0            
            qb_tsandy[np.isnan(qb_tsandy)] = 0
            
            if OPT['keepwavesignal']:
                data['uxt'][it,:] = uxt
                data['uyt'][it,:] = uyt
                data['tau1t'][it,:] = tau1t
                data['qb_tsandx'][it, :] = qb_tsandx  # intra wave transport in x direction
                data['qb_tsandy'][it, :] = qb_tsandy  # intra wave transport in y direction
                data['TT'][it, :] = TT
            
            data['qb_sandx'][it] = 1. / tp1[it] * np.trapz(qb_tsandx, wavetime[it, :]) # integrated over the wave period
            data['qb_sandy'][it] = 1. / tp1[it] * np.trapz(qb_tsandy, wavetime[it, :])
            
    
    # %%
    # Copy variables to output dict
    if OPT['keepextensivedata'] == True:
        data['nu'] = nu
        data['UST'] = UST
        data['beta'] = beta
        data['L'] = wavelen
        data['k'] = k
        data['phi'] = np.rad2deg(phi)
        data['RMob'] = RMob
        data['UBWr'] = UBWr
        data['Uwc'] = Uwc
        data['Cdir'] = Cdir
        data['Abw'] = abw
        data['Tp1'] = tp1
        data['Ubw'] = ubw
        data['Ubwfor'] = ubwfor
        data['Ubwback'] = ubwback
        data['Dstar'] = Dstar
        data['Dsus'] = Dsus
        data['taucr'] = taucr
        data['tauc'] = tauc
        data['tauw'] = tauw
        data['tauc'] = tauc
        data['Tcw'] = Tcw
        data['EBW'] = EBW
        data['EMAXW'] = EMAXW
        data['EMAXC'] = EMAXC
        data['ESW'] = ESW
        data['ESC'] = ESC
        data['ES'] = ES
        data['wsbed'] = wsb
        data['wssus'] = wss
        data['tauCEF'] = tauCEF
        data['tauWEF'] = tauWEF
        data['tauCWE'] = tauCWE
        data['qb_sandvec'] = np.sqrt(data['qb_sandx']**2 + data['qb_sandy']**2)
        data['RCr'] = RCr
        data['RCmr'] = RCmr
        data['RCd'] = RCd
        data['RWr'] = RWr
        data['RC'] = RC
        data['RW'] = RW
        data['RA'] = RA
        data['aR'] = aR
        data['fw'] = fw
        data['fc'] = FC
        data['fc1'] = FC1
        data['fcw1'] = fcw1
        data['DELw'] = DELw
        data['DELm'] = DELm
        data['DS'] = DS
        data['fc1i'] = fc1i
        data['fc11'] = fc11
        data['UCaR'] = UCaR # New code, was VRa in Fortran
        data['UWaR'] = UWaR # New code, was URa in Fortran
        data['profact'] = profact
        data['d'] = d
        data['beta'] = beta
        data['betaw'] = betaw
        data['fw1i'] = fw1i
        data['fc1i'] = fc1i
        data['fc11'] = fc11
        data['CC'] = CC
        data['ubx'] = ubx  # streaming in x direction
        data['uby'] = uby  # streaming in y direction
        
    # %%
    # WAVE-ASYMMETRY-RELATED SUSPENDED TRANSPORT
    #-------------------------------------------------------------------------#
    if OPT['computewaverelated']:
        # Initialize suspended transport due to wave asymmetry
        data['qs_asym'] = np.full((len(ubwfor), 1), np.nan) 
        data['qs_asymx'] = np.full((len(ubwfor), 1), np.nan) 
        data['qs_asymy'] = np.full((len(ubwfor), 1), np.nan)
    
        # Faktor related to ripples inducing delay in suspension of sediment, causing net offshore transport
        Faktor = np.zeros_like(data['Hs'])
        Phasef = -np.tanh(100 * (RWr / (wsb * tp1) - 0.1))
        cond = np.where(abs(ubwfor**3 + ubwback**3) > 0.0001)
        Faktor[cond] = 0.1 * Phasef[cond] * ((ubwfor[cond]**4 - ubwback[cond]**4) / (ubwfor[cond]**3 + ubwback[cond]**3) + ub[cond])
        
        if OPT['keepextensivedata'] == True:
            data['Faktor'] = Faktor    
        
        # Asymmetry-related transport
        for it in range(len(ubwfor)):
            ids = np.where(zvel[it, :] <= 3*DS[it])[0] # only at or below the effective mixing layer thickness
            if len(ids) >= 1: 
                data['qs_asym'][it,0] = np.trapz(c_profile[it, ids]*rhos, zvel[it, ids]) * Faktor[it] * gamma_s
                data['qs_asymx'][it, 0] = np.sin(np.radians(Hdirto[it])) * data['qs_asym'][it]
                data['qs_asymy'][it, 0] = np.cos(np.radians(Hdirto[it])) * data['qs_asym'][it]
            else:
                data['qs_asym'][it, 0] = 0
                data['qs_asymx'][it, 0] = 0
                data['qs_asymy'][it, 0] = 0  
            
    # %%
    # TIME-INTEGRATED BEDLOAD AND SUSPENDED LOAD TRANSPORT
    #-------------------------------------------------------------------------#

    # This step is required because the np.trapz function below only works for inputs larger than 1D
    time = time[:, np.newaxis]  
    data['qs_sandx_dint'] = data['qs_sandx_dint'][:, np.newaxis]  
    data['qs_sandy_dint'] = data['qs_sandy_dint'][:, np.newaxis] 
    data['qb_sandx'] = data['qb_sandx'][:, np.newaxis] 
    data['qb_sandy'] = data['qb_sandy'][:, np.newaxis] 
    
    # Prevent nan propagation into time integration
    data['qb_sandx'][np.isnan(data['qb_sandx'])] = 0
    data['qb_sandy'][np.isnan(data['qb_sandy'])] = 0
    
    # X-direction Total load transport from concentration profiles and bedload, and wave asymmetry if computed
    if OPT['computewaverelated']:
        data['qtot_sandx'] = data['qs_sandx_dint'] + data['qs_asymx'] + data['qb_sandx']  # total load transport (kg/s/m)
    else:
        data['qtot_sandx'] = data['qs_sandx_dint'] + data['qb_sandx']      # total load transport (kg/s/m)
    
    data['qs_sandx_tint'] = np.trapz(data['qs_sandx_dint'], time, axis=0)  # suspended load transport time-integrated (kg/m)
    data['qb_sandx_tint'] = np.trapz(data['qb_sandx'], time, axis=0)       # bedload transport time-integrated (kg/m)
    data['qtot_sandx_tint'] = np.trapz(data['qtot_sandx'], time, axis=0)   # total load transport time-integrated (kg/m)

    # Y-direction Total load transport from concentration profiles and bedload, and wave asymmetry if computed
    if OPT['computewaverelated']:
        data['qtot_sandy'] = data['qs_sandy_dint'] + data['qs_asymy'] + data['qb_sandy']  # total load transport in y direction (kg/s/m)
    else:
        data['qtot_sandy'] = data['qs_sandy_dint'] + data['qb_sandy']       # total load transport in y direction (kg/s/m)
        
    data['qs_sandy_tint'] = np.trapz(data['qs_sandy_dint'], time, axis=0)   # suspended load transport time-integrated (kg/m)
    data['qb_sandy_tint'] = np.trapz(data['qb_sandy'], time, axis=0)        # bedload transport time-integrated (kg/m)
    data['qtot_sandy_tint'] = np.trapz( data['qtot_sandy'], time, axis=0)   # total load transport in y direction time-integrated (kg/m)
    
    # Time-integrated asymmetry-related transport
    if OPT['computewaverelated']:
        data['qs_asymx_tint'] = np.trapz(data['qs_asymx'], time, axis=0)    # wave-related suspended transport in x direction time-integrated (kg/m)
        data['qs_asymy_tint'] = np.trapz(data['qs_asymy'], time, axis=0)    # wave-related suspended transport in y direction time-integrated (kg/m)  

    
    return data
