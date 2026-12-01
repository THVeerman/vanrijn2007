# AUTHOR: Thomas Veerman / Bart Grasmeijer
# CREATED: April 2025
# DESCRIPTION: Main model function of van Rijn's TR2004 model (van Rijn, 2007)

"""

Copyright:
    This software is distributed under an attached license. 
    
"""


# %%
import numpy as np

# Forward-compat: numpy >=2.0 renamed np.trapz to np.trapezoid
if not hasattr(np, 'trapz') and hasattr(np, 'trapezoid'):
    np.trapz = np.trapezoid

# Importing the custom functions
from main.utilities import convert_scalars_to_arrays, filter_opt
from main.wave_orbital_motion import wave_orbital_motion, check_wave_realism
from main.bedslope import bedslope_bx_by, tanbx_tanby
from main.undertow import undertow
from main.bedformRoughness import bedformRoughness
from main.WaveVeloSignalTR2004 import MakeWaveVeloSignal
from main.velocityProfileTR2004 import MakeVelProfCurrents, MakeVelProfWaves
from main.mixingCoeffs import mixingCoeffs
from main.fallVelocity import calc_ws
from main.ShieldsCurveSoulsby import ShieldsCurveSoulsby
from main.calcSedFracs import calc_sedfracs
from main.WaveSignalRuessink import WaveSignalRuessink
from main.velocityProfileAsInput import validate_velocity, process_velocity_profile

# %%
def TR2004(**kwargs):
    
    """
    Main function

    The dictionary OPT contains default values for all inputs to the model.
    Any inputs that are not specified by the user when calling the function will use the default value.
    """
    
    # Default options   
    OPT = {
        'Times': np.arange(0, 1, 1/(24*3600)),  # timesteps in days
        'Hs': None,   # wave height per time step
        'Tp': None,   # wave peak period per time step
        'T': None,    # wave period per time step - only for undertow
        'Hdirto': None,  # wave propagation directions in degrees north
        'U1': None,    # velocity profile in the x-direction per time step - shape [Times, z]
        'V1': None,    # velocity profile in the y-direction per time step - shape [Times, z]
        'Ur': None,    # depth-averaged velocity in the x-direction per time step
        'Vr': None,    # depth-averaged velocity in the y-direction per time step
        'Sx': None,    # local bedslope in the x-positive direction - see README before activating!
        'Sy': None,    # local bedslope in the y-positive direction
        'Undertow': None, # magnitude of the time-averaged velocity under waves (m/s)
        'phi': None,     # angle between the main current direction and wave direction (degrees)
        'zvel': None,    # z of velocity profile per time step (m) - can remain None if input velocity profile is equidistantly spaced in the vertical
        'd': None,       # depth per time step
        'salt': None,    # salinity per time step
        'salmax': 1.0,   # max salinity for flocculation
        'psand': 1,    # fraction of sand (sum of sand, mud, and gravel must be 1)
        'pmud': 0,     # fraction of mud
        'pclay': 0,      # fraction of clay
        'pgravel': 0,  # fraction of gravel
        'nfracs': 1, # number of sediment fractions
        'pfracs': 1, # proportionality of fractions in bed
        'D10': None,   # D10 of bed material (m) - single value 
        'D50': None,   # D50 of bed material (m) - single value 
        'D90': None,    # D90 of bed material (m) - single value 
        'DSI': None,    # List of representative diameter per fraction (typically median)
        'roughType': 'CoastalSea', # CoastalSea, Estuary, or River
        'g': 9.81,      # gravity acceleration (m/s2)
        'nrofsigmalevels': 50,   # number of sigma levels
        'iz': np.arange(1, 51),  # sigma levels
        'nstepsintrawave': 200,  # number of timesteps in which a wave is discretized for intra-wave transport
        'rhos': 2650,  # sediment density (kg/m3)
        'te': 15,      # temperature (degrees C)
        'fSUS': 1,     # calibration coefficient for suspended load, applied to reference concentration -> TO DO: apply to CA or to Qsus? wat doet D3d? Aparte calfac voor CA?
        'fBED': 1,     # calibration coefficient for bedload, applied to bedload transport
        'fSUSw': 1,    # calibration coefficient for wave-related suspended load, applied to wave-related susp. transport (also affected by fSUS!)
        'betamax': 1.5,    # maximum beta value for calibration
        'calbeta': 1,      # calibration for beta
        'overrideDsus': False, # Flag to override the calculation of Dsus in calcSedFracs.py to match D-Morphology behavior
        'facDsus': 1,          # if overrideDsus: Dsus = D50 * facDsus
        'keepextensiveinput': False, # Store all input, including potentially large arrays
        'keepextensivedata': True, # output will contain many intermediate parameters if True, only transports if False
        'keepwavesignal': False,
        'checkwaverealism': False,   # enable a check and enforcement of realistic wave conditions, setting waves to zero if they should be breaking (see check_wave_realism.py) 
        'compute_undertow': False,   # enable the computation of the effect of breaking waves and undertow on velocity and transport (limited implementation, see undertow.py)
        'wss_method': 'VanRijn',        # use 'VanRijn', or 'Soulsby' for alternative equations for settling velocity from Soulsby (1997)
        'Shields_Soulsby': False,       # use alternative equations for the Shields curve from Soulsby 1997
        'wave_asymmetry_method': 'IH',  # set method for wave asymmetry: IH (default) Isobe-Horikawa, RUE: Ruessink (2012)
        'correctpmud': False,           # correct transport rates for sand availability by multiplying with pmud (must also specify pmud) - do not use when nfracs > 1 !
        'recomp_nearbot_velo': False,   # recompute near-bottom velocity using a log profile (only when velo_prof_input=True)
        'velo_prof_inp_rough': None,    # Manning n roughness (s/m^1/3) for near-bottom log profile (required when recomp_nearbot_velo=True)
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
    
    # Prepare output structure (data dict)
    data = {}
    
    # Only save input data (OPT dict) if requested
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

    # Times and dt calculation
    Times = OPT['Times']  # times in days
    data['datenum'] = Times
    ntimes = len(Times)

    # Viscosity
    nu = (4e-5) / (20. + OPT['te'])  # Fluid viscosity (m2/s)
    # nu = ensure_dimensions(nu, ntimes=ntimes)
       
    # Sediment size classes
    dclay = np.array([0.000008]) 
    dsilt = np.array([0.000032])
    dsand = np.array([0.000062])
    dgravel = np.array([0.002])
    
    # Wave Conditions
    data['Hs'] = OPT['Hs']
    data['Tp'] = OPT['Tp']
    data['Hdirto'] = OPT['Hdirto']; Hdirto = data['Hdirto']
       
    # Depth, bed level, and vertical profile
    zvel = OPT['zvel']
    d = OPT['d']
    
    # Salinity
    salt = OPT['salt']
    salmax = OPT['salmax'] # salinity threshold for full flocculation
    
    # Water density (VR1993)
    if OPT['salt'] is None:
         rhow = 1000
    else:
        # Accept a scalar, (ntimes,) or (ntimes, nz); normalise to salt (ntimes, nlev)
        # and a depth-averaged salinity salt_avg (ntimes,) used for water density
        salt = np.asarray(salt, dtype=float)
        if salt.ndim == 0 or salt.size == 1:
            salt = np.full(ntimes, salt.item())
        if salt.ndim == 1:
            if salt.shape[0] != ntimes:
                raise ValueError(f"salt has length {salt.shape[0]}, expected {ntimes} (ntimes)")
            salt_avg = salt
            salt = np.repeat(salt[:, np.newaxis], int(OPT['nrofsigmalevels']), axis=1)
        elif salt.ndim == 2:
            if salt.shape[0] != ntimes:
                raise ValueError(f"salt has shape {salt.shape}, expected first dimension {ntimes} (ntimes)")
            salt_avg = np.nanmean(salt, axis=1)
        else:
            raise ValueError("salt must be a scalar, (ntimes,) or (ntimes, nz) array")
        cl = (salt_avg - 0.03) / 1.805  # given in Van Rijn 1993
        rhow = 1000. + 1.455 * cl - 0.0065 * (OPT['te'] - 4. + 0.4 * cl) ** 2
    
    data['rhow'] = rhow
               
    # Cohesive sediment factor (clay content)
    # From fortran code comment: pclay can be estimated pclay=1-((d50-dclay)/(dsand-dclay))**0.1
    pclay = OPT['pclay'] # Value between 0 and 1, fraction of sediment smaller than 8 micrometer
    
    # Mud content only needed if used to correct sand transport for sand availability
    if OPT['correctpmud'] == True:
        pmud = OPT['pmud']
        if pmud > 1:
            pmud = pmud/100
            print(f'pmud value > 1 ({pmud*100}), assuming conversion from % required - new value: {pmud}')
    
    # Sediment characteristics
    # The input for D10, D50, and D90 should be a single value of the bulk sediment
    nfracs = OPT['nfracs'][0]
    if nfracs == 1:
        print('One sediment fraction')
        D10 = OPT['D10']           # 10th percentile grain size
        D50 = OPT['D50']           # Median grain size
        D90 = OPT['D90']           # 90th percentile grain size
        # Guard against mixed mode input
        if OPT['DSI'] is not None:
            raise ValueError("dsi must not be provided when ns==1; the single fraction equals d50.")
        # The single fraction IS the bulk sediment: cast D50 to shape (1, ntimes) so dsi
        # tracks D50 over time instead of truncating to a single value.
        dsi = np.broadcast_to(np.atleast_1d(D50), (ntimes,)).reshape(1, ntimes).copy()
        pfracs = np.atleast_1d([1])
        egfi = np.atleast_1d([1])       # fraction erodibility index

    # Input D10, D50, D90 may be single value or None but it affects behavior, see calcSedFracs.py       
    elif nfracs > 1:
        print(f'{nfracs} sediment fractions')
        pfracs = np.atleast_1d(OPT['pfracs'])
        dsi_const = np.atleast_1d(OPT['DSI'])
        # Guard: DSI must be time-invariant (shape (nfracs,)); time-varying MF support is deferred
        if dsi_const.ndim > 1:
            raise ValueError(
                "Time-varying DSI (per-fraction grain diameters) is not yet supported when nfracs > 1; "
                "DSI must be a 1D array with one time-invariant value per fraction."
            )
        D10, D50, D90, egfi = calc_sedfracs(dsi_const, pfracs, pclay, nfracs, d10=OPT['D10'], d50=OPT['D50'], d90=OPT['D90'])
        # Broadcast to (nfracs, ntimes): dsi[ised] is then always a (ntimes,) array, same as ns==1
        dsi = np.broadcast_to(dsi_const[:, None], (nfracs, ntimes)).copy()

    # Constants   
    g = OPT['g']        # Gravity constant
    Kappa = 0.4         # von Karman constant
    rhos = OPT['rhos']  # Sediment bulk density (kg/m3)
    
    del_rho = (rhos - rhow) / rhow  # Relative density
    
    # Calibration coefficients
    fSUS = OPT['fSUS']
    fBED = OPT['fBED']
    fSUSw = OPT['fSUSw']
    
    # Vertical levels
    nrofsigmalevels = int(OPT['nrofsigmalevels'])
    iz = OPT['iz']  # Sigma levels  

    # Time steps
    t = np.arange(1, ntimes + 1)  # time steps
    time = (Times[t - 1] - Times[t[0] - 1]) * 24 * 3600  # time in seconds  
    
    # %%
    # DEPTH-AVERAGED VELOCITY
    #------------------------------------------------------------------------#    
    
    """
    Note on giving velocity profiles as input: 
        If 2D(H) data is available, these can be given as Ur and Vr. This is what is possible in TR2004.FOR.
        
        In TR2004.py, it is also possible to give a velocity profile as input. Using profiles as input may be 
        useful in cases where this is availabe as 3D model output or field data from an ADCP. The resolution 
        of such data may not be sufficient to resolve the strong gradients in concentration and velocity near 
        the bed. TR2004 uses log-distributed layers for this reason. 
        
        If flow profiles are given, these will be remapped onto the log-layers (see velocityProfileAsInput.py).
        This includes the option to fit a log-profile through the near-bed layer, which is recommended as 
        otherwise near-bed velocity will be overestimated. However, the depth-averages velocities are needed 
        earlier in the calculations. There will be some difference between depth-averaged velocity
        as calculated from the input profile and from the recomputed profile.
    """
    
    # Determine velocity input type   
    validate_velocity(OPT['Ur'], OPT['Vr'], OPT['U1'], OPT['V1'])
    

    # No depth-averaged values provided, so depth-averaged values will be computed from the profile
    if OPT['Ur'] is None and OPT['Vr'] is None:
        U1 = OPT['U1']
        V1 = OPT['V1']
        velo_prof_input = True
        print('Velocity profiles are specified, depth-averaged velocity will be computed')
        
    # No profile provided, so depth-averaged values will be used to compute a profile later
    elif OPT['U1'] is None and OPT['V1'] is None:
        Ur = OPT['Ur']
        Vr = OPT['Vr']
        velo_prof_input = False
        print('Depth-averaged velocity is specified, velocity profiles will be computed')
    
    
    # Velocity profiles as input – depth-averaged velocity for all bulk calculations
    # (roughness, bedforms, aR, friction). The midpoint/rectangular rule is used because
    # each zvel value is the centre of a finite layer, not a point on a continuous profile.

    #---------------------------------------#
    if velo_prof_input:
        if zvel is None:
            # Equidistant sigma layers: layer thickness is uniform, so mean equals midpoint sum
            Ur   = np.nanmean(U1, axis=1)
            Vr   = np.nanmean(V1, axis=1)
            zvel = d[:, np.newaxis] * iz / nrofsigmalevels # Create zvel because it's not given
        else:
            Ur = np.full(ntimes, np.nan, dtype=float)
            Vr = np.full(ntimes, np.nan, dtype=float)
            z_bounds = np.concatenate([np.zeros((ntimes, 1)),
                                       (zvel[:, :-1] + zvel[:, 1:]) / 2.0,
                                       d[:, None]], axis=1)
            dz = np.diff(z_bounds, axis=1)          # (ntimes, nz)
            Ur = np.nansum(U1 * dz, axis=1) / d
            Vr = np.nansum(V1 * dz, axis=1) / d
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
    
    # Wave parameters (wave_orbital_motion.py)   
    k, wavelen, tp1, abw, ubw, no_wave_mask = wave_orbital_motion(data['Tp'], data['Hs'], d, flowmag, phi, min_period=1.0, g=9.81)
    
    # Check on realistic wave height and steepness, advised if combining measurements with model output
    if OPT['checkwaverealism']:
        unrealistic = check_wave_realism(Hs=data['Hs'], L=wavelen, k=k, h=d, raise_error=False)
    
    if OPT['wave_asymmetry_method'] == 'IH':
       # Wave velocity skewness (Isobe-Horikawa modified by Grasmeijer)
       print('Wave-asymmetry computed following Isobe-Horikawa method')
       rr = -0.4 * data['Hs'] / d + 1.0
       umax = rr * 2 * ubw
       t1 = tp1 * (g / d)**0.5 
       u1 = umax / (g * d)**0.5
       a11 = -0.0049 * t1**2 - 0.069 * t1 + 0.2911
       raIH = -5.25 - 6.1 * np.tanh(a11 * u1 - 1.76)
       raIH[raIH <= 0.5] = 0.5
       rmax = -2.5 * d / wavelen + 0.85
       rmax = np.clip(rmax, 0.62, 0.75)
       ubwfor = umax * (0.5 + (rmax-0.5) * np.tanh( (raIH-0.5) / (rmax-0.5) ))
       ubwback = umax - ubwfor
       
       UBWr = (0.5 * ubwfor**3 + 0.5 * ubwback**3 )**(1/3) # representative peak orbital velocity (Isobe-Horikawa)
       
    elif OPT['wave_asymmetry_method'] == 'RUE':
       # Wave asymmetry and skewness (Ruessink 2012, based on Boechat-Albernaz et al. (2019))
       print('Wave-asymmetry computed following Ruessink method')
       _, ubwfor, ubwback,_,_,_,_ = WaveSignalRuessink(
          Uw=ubw, Hs=data['Hs'], 
          Tp=tp1, k=k, depth=d, 
          nstepsintrawave=OPT['nstepsintrawave'])
       
       UBWr = data['Hs']/np.sqrt(2)*np.pi / (tp1*np.sinh(k*d)) # representative peak orbital velocity (Ruessink) 
      
    else:
       raise ValueError(f'Invalid value for keyword wave_asymmetry_method: {OPT['wave_asymmetry_method']} - must be "IH" or "RUE".')
    
    # Parameter for the wave-current angle (factors in to apparent roughness calculation)
    h2 = phi
    h2[phi > np.pi] = 2 * np.pi - phi[phi > np.pi]
    gamma = 0.8 + h2 - 0.3 * h2**2    
    
    # Parameter vrr represents total flow velocity, including currents and undertow (if present)
    vrr = (flowmag**2 + Undertow**2 + 2 * flowmag * Undertow*np.cos(phi))**0.5 if Undertow is not None else flowmag
    
    # Ratio between wave orbital velocity and total current magnitude, used for apparent roughness
    uratio = UBWr / vrr
    uratio[uratio > 5] = 5
    
    """
    Note on Rmob: 
       The effect of UBWr on mobility parameter does not vary with wave-current angle phi.
       Intuitively, this might not make sense, as phi affects the total bed shear 
       stress for given flow and wave conditions. Waves and currents do interact 
       in the TR2004 model, but not in the mobility parameter; Instead in the 
       roughness (gamma parameter).
    """
    
    # Mobility parameter
    if Undertow is not None:      
        Uhulp = UBWr + abs(Undertow)  # Undertow is included in Fortran but not as such in Van Rijn's 2007 papers
    else:
        Uhulp = UBWr                # Magnitude of wave-related flow velocity
     
    Uwc = np.sqrt(Uhulp**2 + flowmag**2)      # Magnitude of wave+current flow velocity
    RMob = Uwc ** 2 / (del_rho * g * D50)     # Dimensionless mobility parameter (greek letter Psi in VR2007 - Part I)     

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
    # Fall velocities (vectorized over time)
    wsi, wsb, Dstari, Dstar, wss, Dsus = calc_ws(
        dsi = dsi_const if nfracs > 1 else None,  # not accepted by calc_ws when ns==1; the fraction equals d50
        d50 = D50,
        del_rho = del_rho,
        g = g,
        nu = nu,
        ns = nfracs,
        RMob = RMob,
        d10 = D10,
        method = OPT['wss_method'],
        overrideDsus = OPT['overrideDsus'],
        facDsus = OPT['facDsus'] # optional override to match D-MOR, not in TR2004.FOR
    )
    
    # Cohesion factors (VR2007 Part I: "which expresses the effect of a gradually decreasing megaripple roughness for very fine sediment beds")
    fch2 = D50 / (1.5 * dsand)
    fch2 = np.clip(fch2, 0.3, 1)  # Ensure it's between 0.3 and 1
    
    fsilt = dsand / dsi    # Silt factor 
    fsilt[fsilt<=1] =  1   # Ensure it's at least 1
    
    # Coarse particle factor (similar to fch2 but for ripples and coarse particles)
    fcoarse = (0.25 * dgravel / D50)**1.5
    fcoarse[fcoarse >= 1] = 1
    

    # %%    
    # BEDFORMs, ROUGHNESS, REFERENCE HEIGHT
    #------------------------------------------------------------------------#
    """
    It does not make intuitive sense that bedforms instantly adapt to flow conditions.
    Brakenhoff et al. (2020) implemented a relaxation time. This could be one solution.
    They do not advise applying a constant height for bedfroms, as ripples may be washed away during storms.
    Including ripples when they are not actually present leads to large overestimation of sediment transport.
        
    If you operate this model on small timesteps, then implementing a relaxation time for bedform adaptation
    following Brakenhoff et al. (2020) may be a good solution (not implemented here).     
    
    The Van Rijn 2007 bedform model does not account for the cohesive effect of mud on bedforms.
            
    """
    
    # Bedform roughness in separate function
    if OPT['roughType'] in ['River', 'Estuary', 'CoastalSea']:
        RCr, RCmr, RCd, RWr =  bedformRoughness(RMob, fcoarse, fch2, D50, D90, d, data['Hs'], OPT['roughType'])
        
    else:
        ValueError(f"Invalid roughness type ({OPT['roughType']}). Valid input: 'CoastalSea', 'Estuary', 'River'")
    
    
    # Sum all roughness values with optional overwrite from input OPTions
    if ~np.any(np.isnan(OPT['RC'])):
        RC = OPT['RC']
    else:
        RC = np.sqrt(RCr**2 + RCmr**2 + RCd**2) # VR2007 Part I Eq.8

    if ~np.any(np.isnan(OPT['RW'])):
        RW = OPT['RW']
    else:
        RW = RWr 
    
    RC[RC < 0.001] = 0.001
           
    # Apparent roughness - VR2007 Part I Eq.9   
    RA = np.exp(gamma * uratio) * RC        # Apparent roughness (RA)
    RA[RA > 10*RC] = 10*RC[RA > 10*RC]      # The ratio RA/RC has a max value of 10
    RA[RA > 0.5*d] = 0.5*d[RA > 0.5*d]      # Limit apparent roughness to half the water depth
    
    # Reference height
    aa1 = 0.5 * RCr
    aa2 = 0.5 * RWr
    
    # Compute reference height aR with optional overwrite from input OPTions
    if ~np.any(np.isnan(OPT['aR'])):
        aR = OPT['aR']
    else:
        aR = np.maximum(aa1, aa2)
        aR[aR <= 0.01] = 0.01
        # If the reference height is smaller than RC/30 -> set aR to RC/30 + aR
        aRmask = aR <= RC / 30
        aR[aRmask] = RC[aRmask] / 30 + np.maximum(aa1[aRmask], aa2[aRmask]) # Somewhat strange that aR is added back, instead of just a lower limit of RC/30
    
    # %%
    # MIXING LAYER THICKNESS
    #------------------------------------------------------------------------# 
    """
    Note on wave boundary and mixing layer thicknesses:
        DELw is the wave boundary layer, in which orbital motion is reduced to an oscillation
        DELm is the wave mixing layer or effective fluid mixing layer. Even if there are no waves,
        If there are no waves, DELw is zero, but there is still fluid mixing so some DELm value.
        
        Later, DS is also computed, which is the sediment mixing layer. This is equal to DELm unless
        there is wave breaking, in which case DS > DELm        
    """

    DELm = np.zeros_like(RMob) # wave mixing layer thickness
    DELw = np.zeros_like(RMob) # wave boundary layer thickness
    
    # abw = peak orbital excursion, zero if there are no waves
    DELw[abw > 0] = 0.36 * abw[abw > 0] * (abw[abw > 0] / RW[abw > 0]) ** (-0.25) # VR2007 Part II
        
    # Mixing layer thickness is computed differently than stated in VR2007 Part II
    DELm[abw > 0] = 2 * DELw[abw > 0]   
        
    DELm = np.maximum(DELm, RC)
    DELm[DELm <= RA / 29.9] = RA[DELm <= RA / 29.9] / 29.9
    DELm[DELm >= 0.2] = 0.2
    DELm[DELm <= 0.05] = 0.05
    
    # Breaking index gamma with a min value of 1, larger than 1 where breaking occurs
    gambr = np.ones_like(data['Hs'])
    ibr = data['Hs'] / d > 0.4 
    gambr[ibr] = 1 + ((data['Hs'][ibr] / d[ibr]) - 0.4) ** 0.5  
    
    # Sediment mixing layer thickness  
    DS = 2 * gambr * DELw  # (δ_s) effective near-bed sediment mixing layer (VR2007 Part II Eq.3b)
    DS[DS < 0.05] = 0.05
    DS[DS >= 0.2] = 0.2
    
    # %%
    # VELOCITY PROFILE    
    #-------------------------------------------------------------------------#
    print('making velocity profiles...')
    
    # Add new keys to the data dictionary, each with NaN-filled arrays
    if OPT['keepextensivedata']:        
        new_keys = ['z', 'Uz', 'Vz', 'U1', 'V1', 'Salz'] 
        for key in new_keys:
            data[key] = np.full((ntimes, nrofsigmalevels), np.nan)
    
    # Wave profile ----------------------------------------#
    if Undertow is not None:
        output = MakeVelProfWaves(Undertow, Hdirto, d, aR, DELm, RC, RA, nrofsigmalevels, Times) # convert phi back to degrees to work with function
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
    if not velo_prof_input:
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
            data['UCz'] = UCz
            data['zvel'] = zvel
            data['z'] = zvel
            data['Uz'] = Uz
            data['Vz'] = Vz
            data['Salz'] = salt
    #-------------------------------------------------------#
    
    
    # Current profile - supplied as input ------------------#
    elif velo_prof_input:
        output = process_velocity_profile(
            U1, V1, zvel, salt, d, aR, iz, nrofsigmalevels, ntimes, Uw1, Vw1,
            recomp_nearbot_velo=OPT['recomp_nearbot_velo'],
            velo_prof_inp_rough=OPT['velo_prof_inp_rough'],
        )

        Uz   = output['Uz']
        Vz   = output['Vz']
        zvel = output['z_new']   # overwrite with log-spaced grid
        salt = output['salt_new']

        if OPT['keepextensivedata']:
            data['z']    = output['z_new']
            data['U1']   = output['U1_new']
            data['V1']   = output['V1_new']
            data['Salz'] = output['salt_new']
            data['zvel'] = zvel
            data['Uz']   = output['Uz']
            data['Vz']   = output['Vz']
        
        del output # free memory
    #-------------------------------------------------------#

    
    # %%
    # FRICTION
    #-------------------------------------------------------------------------#
    
    # Current-related friction factors
    CC = 18 * np.log10(12 * d / RC)             # Chézy coefficient
    # CC1 = 18 * np.log10(12 * d / D90)         # Grain related Chezy (not used), as seen in VR1993 but based on ks=1*D90 instead of ks=3*D90 (as stated in VR2007 Part II)
    FC = 0.24 * np.log10(12 * d / RC)**(-2.0)   # friction factor (VR1993)
    FC1 = 0.24 * np.log10(12 * d / D90)**(-2.0) # Grain related friction factor. Again, based on 1*D90 instead of 3*D90
    
    # Friction velocity due to currents
    UST = np.sqrt(g) * np.abs(vrr) / CC

    # Wave friction factor (Van Rijn 1993)
    fw = np.exp(-6 + 5.2 * (abw / RW) ** -0.19)               
    fw = np.minimum(fw, 0.3)
    
    # Deactivated this code because it is not used except to store ustarcw for output
    # tauw = 0.25 * rhow * fw * ubw ** 2          # Bed shear stress due to waves
    # ustarw = np.sqrt(tauw / rhow)               # Wave-related friction velocity
    # ustarcw = np.sqrt(UST ** 2 + ustarw ** 2)   # Friction velocity due to combined waves and currents
    # data['ustarcw'] = ustarcw                   
    
    """
    The section below applies D90 for fc1i and fw1ii if NS=1, and dsi[ised] if NS>1
    This is consistent with how it is handled in TR2004.FOR. There, fc1 and fw1
    are used instead of fc1i and fw1ii to compute fcw1 if there is one fraction.
    This occurs as an overwrite, not in the initial computation. 
    """
    
    # Friction factor due to combined waves and currents fcw1 - used for bedload only
    profact = ((-1 + np.log(30 * d / RC)) / np.log(30 * aR / RC)) ** 2 
    acw = np.abs(vrr) / (np.abs(ubw) + np.abs(vrr))
    fcw1 = np.zeros((nfracs, ntimes)) * np.nan

    # Use bulk D90 for NS==1; per-fraction dsi for NS>1 - Van Rijn 2007 Part III
    if nfracs == 1:
        ks = np.atleast_1d(D90)[None, :]   # (1, T) or (1,1) broadcasts over time
    else:
        ks = dsi                           # already (NS, T)
    # ks here is the ks,grain

    # Current-related part (fc11) and wave-related part (fw1i)
    fc1i = 0.24 * np.log10(12 * d[None, :] / ks) ** (-2)   # (NS, T)
    fc11 = 0.25 * fc1i * profact[None, :]                          # (NS, T)
    fw1ii = abw[None, :] / ks                               # (NS, T)
    fw1ii[fw1ii > 0] = fw1ii[fw1ii > 0] ** -0.19
    fw1i = np.exp(-6 + 5.2 * fw1ii)
    fw1i[fw1i > 0.05] = 0.05
    # Combined into one friction factor for currents + waves
    fcw1 = acw[None, :] * fc11 + (1 - acw[None, :]) * fw1i
     
    # Note: The Fortran code includes two more fcw methods but they are commented out.
       
    
    # %%
    # BOTTOM STRESS
    #-------------------------------------------------------------------------#
    # Efficiency factors for bottom stress
    mu_c = FC1 / FC         # Current-related - VR2007 Part II Eq.8
    mu_c[mu_c > 1] = 1
    mu_w = 0.7 / Dstar      # Wave-related - VR2007 Part II Eq.9
    mu_w[Dstar >= 5] = 0.14
    mu_w[Dstar <= 2] = 0.35 
    """
    The calibration of mu_w may be tuned to the wave asymmetry model (IH) used in calibration
    """
    mu_wi = 0.7 / Dstari    # Wave related but for each fraction
    mu_wi = np.where(Dstari >= 5, 0.14, mu_wi)
    mu_wi = np.where(Dstari <= 2, 0.35, mu_wi)
    
    # Wave-current interaction factor (Van Rijn 1993, Appendix A, Step 9)
    term1 = (np.log(30 * DELm / RA) / np.log(30 * DELm / RC)) ** 2
    term2 = ((-1 + np.log(30 * d / RC)) / (-1 + np.log(30 * d / RA))) ** 2
    alfacw = term1 * term2
    alfacw = np.clip(alfacw, 0., 1.)
    
    # Packing and cohesion factors for critical shear stress 
    # maximum bed (/gelling) concentration of pure sand - VR2007 Part I Eq. 1
    cmaxs = 0.65  
    cmax = (D50 / dsand) * cmaxs # actual bed concentration
    cmax[cmax <= 0.05] = 0.05
    cmax[cmax >= cmaxs] = cmaxs
    
    fpack = cmax / cmaxs # packing factor for taucr  - VR2007 Part I Eq. 4a
    fpack[fpack > 1] = 1
    
    fch1 = (dsand / D50) ** 1.5 # cohesion factor for sediment < dsand  - VR2007 Part I Eq. 4a
    fch1[fch1 < 1] = 1
    
    fclay = np.ones_like(pclay) # cohesion factor for clay - VR2007 Part I Eq. 4b
    fclay[pclay >= 0] = (1 + pclay) ** 3 
    fclay[fclay >= 2] = 2
    
    """
    The power 3 for fclay is equivalent to beta_m in Delft3D (Colina Alonso et al. 2020 Deltares).
    In Delft3D this power is applied to 1+pmud, not to 1+pclay as in TR2004.
    This parameter should be 0.75-1.25 if Van Rijn 2007 is coupled with Van 
    Ledden (2003) sand-mud interaction in Delft3D.
    
    Fortran TR2004 comment includes an alternative condition of:
       if(pclay.ge.0..and.d50.ge.dsand)fclay=(1.+Pclay)**3
    
    The implementation in Delft3D appears to be inconsistent with the original code,
    though at this point it is unclear if this was oversight or intentional.
    This is being looked into by Deltares. Last updated December 2025.
    """
    
    # Boundary ranges for ThetaCR computation
    iDstar00 = Dstar <= 4
    iDstar01 = (Dstar > 4) & (Dstar <= 10)
    iDstar02 = (Dstar > 10) & (Dstar <= 20)
    iDstar03 = (Dstar > 20) & (Dstar <= 150)
    iDstar04 = Dstar > 150
    
    # Affects both SF and MF modes, as both use taucr     
    if OPT['Shields_Soulsby'] == True:
        ThetaCR = ShieldsCurveSoulsby(Dstar)
    
    else:
        # Initialize ThetaCR with the same shape as Dstar
        ThetaCR = np.zeros_like(Dstar)
        # Shield's curve according to Van Rijn (not all given in Part I)      
        ThetaCR[iDstar00] = 0.115 / (Dstar[iDstar00]) ** 0.5     # VR2007 Part I Eq.2a / VR1993
        ThetaCR[iDstar01] = 0.14 * Dstar[iDstar01] ** (-0.64)    # VR2007 Part I Eq.2b / VR1993
        ThetaCR[iDstar02] = 0.04 * Dstar[iDstar02] ** (-0.1)     # VR1993
        ThetaCR[iDstar03] = 0.013 * Dstar[iDstar03] ** (0.29)    # VR1993
        ThetaCR[iDstar04] = 0.055                                # VR1993
    
    # Critical bed shear stress
    FCR = 1  # correction factor for critical bed shear stress
    taucr = FCR * fpack * fch1 * fclay * (rhos - rhow) * g * D50 * ThetaCR # VR2007 Part I Eq. 3-4
    
    taucr1 = taucr # TR2004.FOR uses this separately as a taucr including mud, but sets it equal to taucr anyway
        
    tauc = 0.125 * rhow * FC * vrr * vrr
    tauw = 0.25 * rhow * fw * UBWr * UBWr
    USTW = (tauw / rhow)**0.5 # friction velocity due to waves

    # Dimensionless bed-shear stress parameter Tc and Tcw 
    # Method for Tc an Tcw is different from VR1993 but not elaborated on in VR2007

    # Not used:
    # tauce = mu_c * tauc      
    # Tc = (tauce - taucr) / taucr
    # Tc = np.maximum(0.0001, Tc) 

    # Total bed shear stress (only used in computation of CA)
    tauc_eff = mu_c * alfacw * tauc 
    tauw_eff = mu_w * tauw           
    taucw_eff = tauc_eff + tauw_eff  
    
    # RRR1 factor increases Tcw near beginning of motion -> more abrupt initiation of transport
    RRR1 = 0.8 + 0.2 * ((taucw_eff / taucr - 0.8) / 1.2) # RRR1 is not mentioned in VR1993 or VR2007
    RRR1[RRR1 <= 0.8] = 0.8
    RRR1[RRR1 >= 1] = 1    
    Tcw = (taucw_eff - RRR1 * taucr) / taucr # VR2007 Part II Eq.6
    Tcw = np.maximum(0.0001, Tcw) 
    # Thetacw = taucw_eff / ((rhos - rhow) * g * D50)     # not used

    # Compute critical bottom stress per fraction
    taucri = np.zeros((nfracs, ntimes))
    for ised in range(nfracs):
        # Shields parameter for this fraction
        ThetaCRi = np.zeros_like(Dstari[ised])
        iDstar00 = Dstari[ised] <= 4
        iDstar01 = (Dstari[ised] > 4) & (Dstari[ised] <= 10)
        iDstar02 = (Dstari[ised] > 10) & (Dstari[ised] <= 20)
        iDstar03 = (Dstari[ised] > 20) & (Dstari[ised] <= 150)
        iDstar04 = Dstari[ised] > 150
        ThetaCRi[iDstar00] = 0.115 / (Dstari[ised][iDstar00]) ** 0.5
        ThetaCRi[iDstar01] = 0.14 * Dstari[ised][iDstar01] ** (-0.64)
        ThetaCRi[iDstar02] = 0.04 * Dstari[ised][iDstar02] ** (-0.1)
        ThetaCRi[iDstar03] = 0.013 * Dstari[ised][iDstar03] ** (0.29)
        ThetaCRi[iDstar04] = 0.055
        # Fractional critical shear stress -> not actually used for transport, see Tcwi below
        taucri[ised, :] = FCR * fpack * fch1 * fclay * (rhos - rhow) * g * dsi[ised] * ThetaCRi

    if nfracs == 1:
        Tcwi = Tcw[None,:] # Tcwi is used for CA. If nfracs==1, it is equal to Tcw.
    else:
        Tcwi = np.full((nfracs, ntimes), np.nan)
        for ised in range(nfracs):
            taucee = 0.125 * alfacw * rhow * fc1i[ised] * vrr**2
            tauwee = 0.25 * mu_wi[ised] * fw * UBWr**2 * rhow
            tacwee = taucee + tauwee     
            Rlamda = (dsi[ised]/D50)**0.25
            Tcwi[ised,:] = Rlamda * ((tacwee - RRR1 * taucr * (dsi[ised]/D50) * (egfi[ised])) / (taucr * (dsi[ised]/D50)))
            Tcwi[ised,:] = np.maximum(Tcwi[ised,:], 0.0001)  # Ensure Tcwi is not zero to avoid division by zero errors later

    # %%
    # CONCENTRATION PROFILE AND MIXING
    #-------------------------------------------------------------------------#
    
    # Initialize profiles as a 3D array with shape (nfracs, time, levels)
    c_profile, ESC, ESW, ES = map(lambda _: np.full((nfracs, ntimes, nrofsigmalevels), np.nan), range(4))
    
    # Initialize other variables as 2D arrays with shape (nfracs, time)
    CA, EBW, EMAXW, EMAXC, ffloc, fhs, fi, beta, betaw = map(lambda _: np.zeros((nfracs, ntimes)), range(9))

    # Loop over fractions
    #-------------------------------------------------------------#    
    for ised in range(nfracs):    
    
        # Reference concentration - VR2007 Part II Eq.5
        if OPT['correctpmud'] == False:
            CA[ised,:] = fSUS * 0.015 * fsilt[ised] * (1 - pclay) * dsi[ised] / aR * Dstari[ised] ** (-0.3) * Tcwi[ised] ** 1.5  # (m3/m3) 
        elif OPT['correctpmud'] == True:
            CA[ised, :] = fSUS * 0.015 * fsilt[ised] * (1 - pmud) * dsi[ised] / aR * Dstari[ised] ** (-0.3) * Tcwi[ised] ** 1.5  # (m3/m3) 
        CA[ised,:] = np.minimum(CA[ised,:], 0.05)
        
        # Mixing parameters
        beta[ised,:] = 1 + 2 * (wsi[ised]/ UST) ** 2 # Larger beta gives larger concentrations
        beta[ised,:][beta[ised,:] >= OPT['betamax']] = OPT['betamax']
        betaw[ised,:] = 1 + 2 * (wsi[ised] / USTW) ** 2
        betaw[ised,:][betaw[ised,:] >= OPT['betamax']] = OPT['betamax']
               
        Fdamp = np.sqrt(250 / RMob)
        Fdamp[Fdamp >= 1] = 1
        Fdamp[Fdamp <= 0.1] = 0.1
        
        # Mixing coefficients (m2/s)
        EBW[ised, :] = 0.018 * Fdamp * betaw[ised, :] * gambr * DS * UBWr   # VR2007 Part II Eq.4b
        EMAXW[ised, :] = 0.035 * gambr * d * data['Hs'] / data['Tp']        # VR2007 Part II Eq.4a
        EMAXW[ised, data['Tp'] < 1] = 0
        EMAXW[ised, EMAXW[ised, :] <= EBW[ised, :]] = EBW[ised, EMAXW[ised, :] <= EBW[ised, :]]
        EMAXW[ised, EMAXW[ised, :] >= 0.05] = 0.05
        EMAXC[ised, :] = 0.25 * Kappa * UST * d * beta[ised, :]             # VR1993 Appendix A - Step 12
        
        """
        For the concentration profile, Van Rijn uses the per-fraction CA to start.
        However, this is not the actual near-bottom sediment concentration, either
        total or of the fraction, as the proportionality factor psi (pfracs) is not
        applied first. Only when saving the profile is it applied. This implies the
        damping (fi) and hindered settling (fhs) parameters are computed per fraction
        based solely on that fraction's properties, assuming no other fractions are present.
        I have followed Van Rijn's method here. A sensible adjustment may be to make
        concentration feedback effects be related to the bulk concentration.
        """
        
        # Initialize concentration profile
        c_profile[ised,:,0] = CA[ised,:]      # Starting concentration (m3/m3)
        dz = np.diff(zvel, axis=1)            # Compute depth differences along the depth axis
        c0 = 0.65                             # Gelifluction concentration aka maximum bed concentration (assumes porosity=0.35)
    
        # Compute mixing profiles - function in separate file mixingCoeffs.py
        ESC[ised,:], ESW[ised,:] = mixingCoeffs(DS, d, EBW[ised,:], EMAXW[ised,:], EMAXC[ised,:], zvel)
        
        # Combined mixing coefficient profile - VR2007 Part II Eq.3a
        ES[ised,:] = np.sqrt(ESW[ised,:]**2 + ESC[ised,:]**2)
        
        # Numerical integration loop over depth
        for i in range(1, nrofsigmalevels):
                c1 = c_profile[ised,:,i-1]
                
                # Compute fi damping effect due to fine sediment - VR2007 Part II Eq. 15a-b
                # fch2 is extra damping due to fine silt and clay, Eq.15b, 
                # also used in RCmr but with a different physical meaning
                fi = fch2 * (1 + (c1/c0)**0.8 - 2.0*(c1/cmaxs)**0.4) 
                fi = np.maximum(fi, 0.01)
                                               
                # Compute hindered settling effect - VR2007 Part II Eq.14b
                fhs = (1 - 0.65 * c1 / cmax) ** 5
                fhs = np.maximum(fhs, 0.01)
                                
                # Compute flocculation factor ffloc0 (VR2007 Part II Eq. 12)
                Efloc = np.maximum((dsand / dsi[ised]) - 1, 0)
                Efloc = np.minimum(Efloc, 3.0)
                
                Fhulp = 4.0 + np.log10(2 * c1 / cmax)
                Fhulp = np.maximum(Fhulp, 1)
                
                ffloc0 = np.zeros_like(Fhulp)
                # Vectorized form of "if dsi[ised] < dsand" (dsi[ised] may be an array)
                ffloc0 = np.where(dsi[ised] < dsand, Fhulp**Efloc, ffloc0)
                ffloc0 = np.clip(ffloc0, 1, 10) # Bounds [1 <= ffloc0 <= 10]
                
                # Effect of salinity on flocculation
                sa = salt[:,i] # salinity at z, shape (ntimes,)
                ffloc = np.where(sa < salmax, (ffloc0 - 1) * sa / salmax + 1, ffloc0)
                ffloc = np.maximum(ffloc, 1.0)
                
    
                """
                The ODE dc/dz = K(c,z)·c is separable, with exact solution over a step:

                    c[i] = c[i-1] · exp( ∫ K/ES(z) dz )

                where K = -ws·fhs·ffloc/fi is treated as constant, evaluated at c[i-1]
                (first-order in the nonlinear terms; non-negativity guaranteed since exp > 0).
                The integral of 1/ES is approximated by Simpson's rule using ES at both
                endpoints and at the step midpoint:

                    ∫ 1/ES dz ≈ (1/ES[i-1] + 4/ES_mid + 1/ES[i]) / 6 · dz

                ES_mid is computed analytically from the known piecewise profile formulas rather
                than interpolated from the grid, because (1) the ESC component is quadratic in z,
                making 1/ES convex and the trapezoidal rule a systematic overestimate; 
                (2) ESW has slope discontinuities at z=DS and z=0.5·d (flat→linear→flat), 
                so a grid step straddling either breakpoint is misrepresented
                by endpoint-only approximations. The analytical midpoint applies the correct
                piecewise branch at z_mid regardless of which zone it falls in.

                The Fortran (TR2004.FOR) uses an exponential step Y = YOLD·exp(FF·dz) with a
                4-substep left-endpoint Riemann sum per grid interval. Because ES increases with
                z, left-endpoint sums overestimate the integral of 1/ES, causing slightly more
                decay (lower concentrations) than the midpoint Simpson's rule. 
                """

                #-------------------------------------------------------------#
                K = -wsi[ised] * fhs * ffloc / fi
                # ES at step midpoint: computed analytically from the known piecewise mixing profile
                z_mid = 0.5 * (zvel[:,i-1] + zvel[:,i])
                denom = np.maximum(0.5*d - DS, 1e-12) # avoid division by zero if DS >= 0.5*d
                ESW_mid = np.where(z_mid <= DS, EBW[ised,:],
                          np.where(z_mid >= 0.5*d, EMAXW[ised,:],
                                   EBW[ised,:] + (EMAXW[ised,:] - EBW[ised,:]) * (z_mid - DS) / denom))
                ESC_mid = np.where(z_mid < 0.5*d,
                                   EMAXC[ised,:] - EMAXC[ised,:] * (1 - 2*z_mid/d)**2,
                                   EMAXC[ised,:])
                ES_mid = np.sqrt(ESW_mid**2 + ESC_mid**2)
                inv_ES_int = (1/ES[ised,:,i-1] + 4/ES_mid + 1/ES[ised,:,i]) / 6
                c_profile[ised,:,i] = c_profile[ised,:,i-1] * np.exp(K * inv_ES_int * dz[:,i-1])
                #-------------------------------------------------------------#

                # Alternative: Heun predictor-corrector (trapezoidal rule on the linear ODE dc/dz = K*c/ES)
                # This gave results ~5% higher than Fortran; 
                # dcdz_pred = K * c_profile[ised,:,i-1] / ES[ised,:,i-1]
                # c_pred = np.maximum(c_profile[ised,:,i-1] + dcdz_pred * dz[:,i-1], 0)
                # dcdz = K * (c_profile[ised,:,i-1] / ES[ised,:,i-1] + c_pred / ES[ised,:,i]) / 2
                # c_profile[ised,:,i] = np.maximum(c_profile[ised,:,i-1] + dcdz * dz[:,i-1], 0)
                
    # End of loop over fractions
    #-------------------------------------------------------------#
    
    # Store results
    if OPT['keepextensivedata']:
       data['csand'] = np.zeros_like(c_profile)
       for ised in range(nfracs):
          data['csand'][ised,:,:] = c_profile[ised,:,:] * pfracs[ised] * rhos # mass concentration profile (kg/m3)
    data['CA'] = CA
    data['csandref'] = CA * rhos  # CA in kg/m3

    # %%
    # SUSPENDED SAND TRANSPORT
    #-------------------------------------------------------------------------#   
    # Sand transport calculations
    data['qsx'] = np.zeros_like(c_profile)
    data['qsy'] = np.zeros_like(c_profile)
    for ised in range(nfracs):
       data['qsx'][ised,:,:] = Uz[None,:,:] * c_profile[ised,:,:] * pfracs[ised] * rhos # (kg/m2/s)
       data['qsy'][ised,:,:] = Vz[None,:,:] * c_profile[ised,:,:] * pfracs[ised] * rhos # (kg/m2/s)
    
    # Convert NaN (location is dry) values to 0 
    data['qsx'][np.isnan(data['qsx'])] = 0            
    data['qsy'][np.isnan(data['qsy'])] = 0
    
    # Ensure no suspended transport in (below) lowest z-level -> that's bedload
    data['qsx'][:, :, 0] = 0
    data['qsy'][:, :, 0] = 0
    
    zvel_exp = np.expand_dims(zvel, axis=0)  # shape (1, time, levels)
    # Depth-integrated suspended sand transport         
    data['qsx_dint'] = np.trapz(data['qsx'], zvel_exp, axis=2)
    data['qsy_dint'] = np.trapz(data['qsy'], zvel_exp, axis=2)  
    data['qs_dint'] = np.sqrt(data['qsx_dint']**2 + data['qsy_dint']**2)
    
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
    ub[no_wave_mask] = 0  # Prevent NaN propagation when tp1=0
    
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
    # INTRA-WAVE VELOCITY AND BEDLOAD TRANSPORT
    #-------------------------------------------------------------------------#
    
    # initialize arrays
    data['qbx'] = np.zeros((nfracs, ntimes))
    data['qby'] = np.zeros((nfracs, ntimes))
    
    # Number of steps in which the wave period is discretized
    nstepsintrawave = OPT['nstepsintrawave'].astype('int')[0]
   
    # Initialize intra-wave data storage if requested   
    if OPT['keepwavesignal']:
       data['TT'] = np.zeros((ntimes, nstepsintrawave))
       data['qb_tsandx'] = np.zeros((nfracs, ntimes, nstepsintrawave))
       data['qb_tsandy'] = np.zeros((nfracs, ntimes, nstepsintrawave))
       data['uxt'] = np.zeros((ntimes, nstepsintrawave))
       data['uyt'] = np.zeros((ntimes, nstepsintrawave))
       data['tau1t'] = np.zeros((ntimes, nstepsintrawave))
    
    """
    If using Ruessink wave signal, it is used here too for the near-bed velocity (recomputed instead of saved)
    """
    if OPT['wave_asymmetry_method'] == 'IH':
        # Lengths of the forward and backward motion parts of the wave period
        tfor = ubwback / (ubwfor + ubwback) * tp1 
        tback = tp1 - tfor        
        
        # Vectorized computation of intra-wave orbital velocity signals for all time steps
        udtx, udty, wavetime = MakeWaveVeloSignal(ubwfor, ubwback, tfor, tback, tp1, Hdirto, nstepsintrawave)
        
    elif OPT['wave_asymmetry_method'] == 'RUE':
        ut1, _, _, _, _, _, wavetime  = WaveSignalRuessink(Uw=ubw, Hs=data['Hs'], Tp=tp1, k=k, depth=d, nstepsintrawave=nstepsintrawave)
       
        # Calculate velocity components in x and y directions (already done for IH in MakeWaveVeloSignal)
        udtx = ut1 * np.sin(np.radians(Hdirto[:, None]))  # Shape: (ntimes, ntime)
        udty = ut1 * np.cos(np.radians(Hdirto[:, None]))  # Shape: (ntimes, ntime)
    
    
    # Total intra-wave velocity including orbital motion (udt) and mean currents from wave-induced streaming and undertow (ubtot) and main currents (UCaR)
    # Vectorized computation - shape: (ntimes, nstepsintrawave)
    uxt = udtx + ubtotx[:, None] + (UCaR * np.sin(np.radians(Cdir)))[:, None] 
    uyt = udty + ubtoty[:, None] + (UCaR * np.cos(np.radians(Cdir)))[:, None]
    
    # Intra-wave velocity vector - shape: (ntimes, nstepsintrawave)
    utvec = np.sqrt(uxt**2 + uyt**2)
    
    # Bedslope along (s) and normal (n) to the current direction - unused        
    # BSLS = (tanbx[:, None] * uxt / np.abs(utvec)) + (tanby[:, None] * uyt / np.abs(utvec))
    # BSLN = (tanbx[:, None] * uyt / np.abs(utvec)) + (tanby[:, None] * uxt / np.abs(utvec))
    # fsl1 = 1./(1. - BSLS/tanif)
    # # Fortran comments:
    # # fsl1=Bagnold factor; can be better applied after time-averaging of bed load (see below fsl3)
    # # BSLS and BSLN are positive for downsloping beds
    # # BSLS is the tangens of the slope in direction of velocity vecor (s-direction)
    # # fsl1=1./(1.+bsls/tanif)if BSLS is defined to be negative for downsloping bed
    # angleB = np.arctan(BSLS)
    # angleG = np.arctan(BSLN)
    # angleP = np.arctan(tanif) 
    # fsl2 = (1-angleB/angleP)**0.75*(1-angleG/angleP)**0.37 # shape (ntimes, nstepsintrawave)
    # # fsl2 = np.sin(np.arcatan(tanif) + np.arctan(BSLS))/ np.sin(np.arcatan(tanif)) # Alternative unused line in fortra      
    
    # D50 cast to a (ntimes, 1) column to broadcast against (ntimes, nstepsintrawave) arrays below
    D50_col = np.atleast_1d(D50)[:, None]

    # Loop over sediment fractions (but vectorized over time)
    for ised in range(nfracs):
    
        # Effect of bedslope on critical shear stress -> unused
        # taucr[it] = taucr[it] * fsl2
        
        """
        Van Rijn 2007 Part III describes several methods of MF bedload, which are
        also in TR2004.FOR as comments. Here, only the uncommented method is implemented.
        """          
        
        # Instantaneous bottom stress - VR2007 Part I Eq.10             
        tau1t = 0.5 * rhow[:, None] * fcw1[ised, :, None] * utvec**2            
        RRR2 = 0.8 + 0.2 * ((tau1t / taucr[:, None] - 0.8) / 1.2)
        RRR2[RRR2 <= 0.8] = 0.8
        RRR2[RRR2 >= 1.0] = 1.0
        
        # This fraction's diameter, cast to a column for broadcasting against intra-wave arrays
        dsi_col = dsi[ised][:, None]

        # Correction factor for hiding/exposure - Van Rijn 2007 Part III - only active in MF-mode
        # Larger grains are more exposed and experience more drag, smaller grains are hidden and experience less drag
        Rlamda = (dsi_col/D50_col)**0.25 
        
        taucr2 = taucr1[:, None] #* fsl2
        TT = Rlamda * ((tau1t - RRR2 * taucr2 * (dsi_col / D50_col) * egfi[ised]) / (taucr[:, None] * (dsi_col / D50_col)))
        TT = np.maximum(0.0001, TT)
        uster1t = np.sqrt(tau1t / rhow[:, None])      
        
        # Intra-wave bedload transport sbt - VR2007 Part I Eq.10
        fsilti = np.maximum(dsand / dsi_col, 1)  
        if OPT['correctpmud'] == False:
            sbt = fBED * 0.5 * fsilti * (1. - pclay) * dsi_col * rhos * uster1t * TT ** 1.0 / (Dstari[ised, :, None] ** 0.3) #* fsl1 -> bedslope factor, unused
        elif OPT['correctpmud'] == True:
            sbt = fBED * 0.5 * fsilti * (1. - pmud) * dsi_col * rhos * uster1t * TT ** 1.0 / (Dstari[ised, :, None] ** 0.3) # corrected for sand availability
        
        # Per-fraction vector components
        qb_tsandx = uxt / utvec * sbt * pfracs[ised]
        qb_tsandy = uyt / utvec * sbt * pfracs[ised]

        # Convert NaN (location is dry) values to 0 
        qb_tsandx[np.isnan(qb_tsandx)] = 0            
        qb_tsandy[np.isnan(qb_tsandy)] = 0
        
        # Store wave signal data only for the last sediment fraction to save memory
        if OPT['keepwavesignal'] and ised == nfracs - 1:
            data['uxt'] = uxt
            data['uyt'] = uyt
            data['tau1t'] = tau1t
            data['qb_tsandx'][ised, :, :] = qb_tsandx  # intra wave transport in x direction
            data['qb_tsandy'][ised, :, :] = qb_tsandy  # intra wave transport in y direction
            data['TT'] = TT
        elif OPT['keepwavesignal']:
            data['qb_tsandx'][ised, :, :] = qb_tsandx  # intra wave transport in x direction
            data['qb_tsandy'][ised, :, :] = qb_tsandy  # intra wave transport in y direction

        # Time-integrated bedload transport (vectorized over time)
        # For wave timesteps: integrate over the wave period
        if np.any(~no_wave_mask):
            data['qbx'][ised, ~no_wave_mask] = 1. / tp1[~no_wave_mask] * np.trapz(qb_tsandx[~no_wave_mask, :], wavetime[~no_wave_mask, :], axis=1)
            data['qby'][ised, ~no_wave_mask] = 1. / tp1[~no_wave_mask] * np.trapz(qb_tsandy[~no_wave_mask, :], wavetime[~no_wave_mask, :], axis=1)
        # For current-only timesteps (tp1 == 0): orbital velocity is zero so transport is constant over the wave
        # period; take the instantaneous value directly instead of dividing by tp1 (zero)
        if np.any(no_wave_mask):
            data['qbx'][ised, no_wave_mask] = qb_tsandx[no_wave_mask, 0] # all values over the wave period are the same
            data['qby'][ised, no_wave_mask] = qb_tsandy[no_wave_mask, 0] # so we just take the first one
        data['qb'] = np.sqrt(data['qbx']**2 + data['qby']**2)

       
    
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
        data['mu_c'] = mu_c
        data['mu_w'] = mu_w
        data['EBW'] = EBW
        data['EMAXW'] = EMAXW
        data['EMAXC'] = EMAXC
        data['ESW'] = ESW
        data['ESC'] = ESC
        data['ES'] = ES
        data['wsbed'] = wsb
        data['wssus'] = wss
        data['wsi'] = wsi
        data['tauc_eff'] = tauc_eff
        data['tauw_eff'] = tauw_eff
        data['taucw_eff'] = taucw_eff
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
        data['UCaR'] = UCaR # New name, was VRa in Fortran
        data['UWaR'] = UWaR # New name, was URa in Fortran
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
        
        if nfracs > 1:
           data['Dstari'] = Dstari
           data['mu_wi'] = mu_wi
           data['Tcwi'] = Tcwi
           data['taucri'] = taucri

        
    # %%
    # WAVE-ASYMMETRY-RELATED SUSPENDED TRANSPORT
    #-------------------------------------------------------------------------#
    # Initialize suspended transport due to wave asymmetry
    data['qs_asym'] = np.full((nfracs, len(ubwfor)), np.nan) 
    data['qs_asymx'] = np.full((nfracs, len(ubwfor)), np.nan) 
    data['qs_asymy'] = np.full((nfracs, len(ubwfor)), np.nan)
  
    # Factor related to ripples inducing delay in suspension of sediment, causing net offshore transport
    gamma_f = 0.1 # phase lag factor
    Phasef = gamma_f * -np.tanh(100 * (RWr / (wsb * tp1) - 0.1)) # phase lag parameter

    """
    VR2007 Part II Eq.18 sets gamma_f to 0.1, but it is noted that
    this is modified so transport can be offshore over a rippled bed. This is because
    ripples can induce a phase lag between velocity and concentration with irregular waves.
    This is represented by the phase lag parameter Phasef.    
    The paper calls gamma_f in input switch, (either constant or related to the phase lag parameter),
    but it appears to always use both.
    """
    
    # Faktor expresses how asymmetric the peak onshore and offshore velocities are
    Faktor = np.zeros_like(data['Hs'])
    cond = np.where(abs(ubwfor**3 + ubwback**3) > 0.0001)
    Faktor[cond] = Phasef[cond] * ((ubwfor[cond]**4 - ubwback[cond]**4) / (ubwfor[cond]**3 + ubwback[cond]**3) + ub[cond])
   
  
    if OPT['keepextensivedata'] == True:
        data['Faktor'] = Faktor    
   
    # Asymmetry-related transport (vectorized over time)
    for ised in range(nfracs):
        below_mixing = zvel <= (3 * DS[:, None])  # shape (nfracs, ntimes, nrofsigmalevels)
        # Depth-integrated concentration profile below 3 times the mixing height - VR2007 Part II Eq.18
        qs_asym = np.array([
            np.trapz(c_profile[ised, it, below_mixing[it, :]] * pfracs[ised] * rhos, zvel[it, below_mixing[it,:]]) if np.any(below_mixing[it, :]) else 0
            for it in range(len(ubwfor))
        ])
       
        data['qs_asym'][ised, :] = qs_asym * Faktor * fSUSw
        data['qs_asymx'][ised, :] = np.sin(np.radians(Hdirto)) * data['qs_asym'][ised, :]
        data['qs_asymy'][ised, :] = np.cos(np.radians(Hdirto)) * data['qs_asym'][ised, :]
            
    # %%
    # TIME-INTEGRATED BEDLOAD AND SUSPENDED LOAD TRANSPORT
    #-------------------------------------------------------------------------#
   
    # Prevent nan propagation into time integration
    data['qbx'][np.isnan(data['qbx'])] = 0
    data['qby'][np.isnan(data['qby'])] = 0

    # Total suspended transport incl. qsasym 
    # Only useful to compare with the susp.l.trsp. from TR2004.FOR, which automatically includes wave asym transport
    if OPT['keepextensivedata'] == True:
        data['qsus_totx_dint'] = np.full((nfracs, ntimes), np.nan)
        data['qsus_toty_dint'] = np.full((nfracs, ntimes), np.nan)        
        for ised in range(nfracs):
           data['qsus_totx_dint'][ised,:] = data['qsx_dint'][ised, :] + data['qs_asymx'][ised, :] # x-direction (kg/s/m)
           data['qsus_toty_dint'][ised,:] = data['qsy_dint'][ised, :]  + data['qs_asymy'][ised, :] # y-direction (kg/s/m)
        data['qsus_tot_dint'] = np.sqrt(data['qsus_totx_dint']**2 + data['qsus_toty_dint']**2)
    
    # Total load transport from concentration profiles and bedload, and wave asymmetry
    data['qtotx'] = data['qsx_dint'] + data['qs_asymx'] + data['qbx']  # x-direction total load (kg/s/m)
    data['qtoty'] = data['qsy_dint'] + data['qs_asymy'] + data['qby']  # y-direction total load (kg/s/m)
    data['qtot'] = np.sqrt(data['qtotx']**2 + data['qtoty']**2) # total load vector magnitude (kg/s/m)

    
    # Transport values integrated over the full duration of the model timespan
    # X-direction
    data['qsx_tint'] = np.trapz(data['qsx_dint'], time, axis=1)  # suspended load transport time-integrated (kg/m)
    data['qs_asymx_tint'] = np.trapz(data['qs_asymx'], time, axis=1)    # wave-related suspended transport in x direction time-integrated (kg/m)
    data['qbx_tint'] = np.trapz(data['qbx'], time, axis=1)       # bedload transport time-integrated (kg/m)
    data['qtotx_tint'] = np.trapz(data['qtotx'], time, axis=1)   # total load transport time-integrated (kg/m)
    # Y-direction
    data['qsy_tint'] = np.trapz(data['qsy_dint'], time, axis=1)   # suspended load transport time-integrated (kg/m)
    data['qs_asymy_tint'] = np.trapz(data['qs_asymy'], time, axis=1)    # wave-related suspended transport in y direction time-integrated (kg/m)
    data['qby_tint'] = np.trapz(data['qby'], time, axis=1)        # bedload transport time-integrated (kg/m)
    data['qtoty_tint'] = np.trapz( data['qtoty'], time, axis=1)   # total load transport in y direction time-integrated (kg/m)

    #%%
    # FRACTION-AGGREGATED VALUES
    #-------------------------------------------------------------------------#
    
    # If more than one fraction, store fractional transport as a separate array with a fraction dimension
    if nfracs > 1:
       keylist = ['qsx_dint','qsy_dint', 'qs_dint', 'qbx', 'qby', 'qb',
                  'qs_asym', 'qs_asymx', 'qs_asymy', 'qtotx', 'qtoty', 'qtot',
                  'csand', 'qsx', 'qsy', 'qsus_tot_dint']
       
       # Variables without a z dimension
       for key in keylist:
          if key not in data.keys():
              continue
          data[key + '_frac'] = data[key]
          aggval = np.nansum(data[key], axis=0)
          data[key] = aggval
            
    # remove fractions dimension from data if only one fraction is used
    elif nfracs == 1:
       keylist = ['qsx_dint','qsy_dint', 'qsy_dint', 'qbx', 'qby', 'qb', 'qs_asymx', 'qs_asymy', 
                  'qsx', 'qsy', 'qs_asym', 'qtotx', 'qtoty', 'qtot']
       if OPT['keepextensivedata']:
           keylist += ['csand', 'EMAXW', 'EMAXC', 'EBW', 'ESW', 'ESC', 'ES', 'fc1i', 'fc11', 'fw1i', 'betaw']
       for key in keylist:
          data[key] = data[key].squeeze()
       
    return data
