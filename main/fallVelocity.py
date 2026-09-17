# -*- coding: utf-8 -*-
"""
Created on Tue Jul  1 14:58:40 2025

@author: Thomas Veerman
"""

import numpy as np

def ws_Soulsby(Dstar, D50, nu):
    """
    Fall velocity based on Soulsby (1997, p134)
    
    Input: 
        Dstar: dimensionless grain size (-)
        D50:   median grain size (m)
        nu:    kinematic viscosity of water (m2/s)
        
    Output:
        ws:    settling velocity (m/s)
    """
    
    A = 10.36 # calibrated parameter
    ws = nu/D50 * ( (A**2 + 1.049 * Dstar**3)**(1/2) - A )
    
    return ws

def calc_Dsus(D10, D50, RMob, dsilt=0.000032):
    """
    Grain diameter of suspended sediment as detailed in Van Rijn (2007, Part II) . Only used if nfracs=1.
    """
    RMob = np.atleast_1d(RMob).astype(float)
    D50 = float(D50)
    D10 = float(D10)
    Dsus = (1 + 0.0006 * (D50 / D10 - 1.0) * (RMob - 550)) * D50
    
    # Conditions from Fortran (vectorized)
    mask_ge_550 = RMob >= 550.0
    Dsus[mask_ge_550] = D50
    Dsus = np.where(Dsus <= 0.5 * (D10 + D50), 0.5 * (D10 + D50), Dsus)
    Dsus = np.where(Dsus <= 0.5 * dsilt, 0.5 * dsilt, Dsus)
    if D50 <= dsilt:
        Dsus = np.ones_like(RMob) * D50

    return Dsus

def ws_van_rijn(d, del_rho, g, nu, dsand, dgravel):
    """
    Vectorized Van Rijn fall velocity helper function.
    d can be scalar or array for grain diameter.
    del_rho and nu must be arrays of same time shape.
    """
    
    # Force d to time-shape
    nt = del_rho.shape[0]
    if np.isscalar(d):
        d = np.full(nt, d, dtype=float)

    ws = np.empty_like(del_rho, dtype=float)

    mask1 = d < 1.5 * dsand
    mask2 = (d >= 1.5 * dsand) & (d < 0.5 * dgravel)
    mask3 = d >= 0.5 * dgravel

    ws[mask1] = (del_rho[mask1] * g * d[mask1]**2) / (18.0 * nu[mask1])

    dh = 0.01 * g * del_rho * d**3 / (nu**2)
    ws[mask2] = (10.0 * nu[mask2] / d[mask2]) * (np.sqrt(1.0 + dh[mask2]) - 1.0)

    ws[mask3] = 1.1 * np.sqrt(del_rho[mask3] * g * d[mask3])

    return ws


def calc_ws(dsi, d50, del_rho, g, nu, ns, RMob, d10=None, method='VanRijn', overrideDsus=False, facDsus=None):
    """
    Compute fall velocities for multiple sediment fractions and bed material,
    adapted from the TRANSPOR2004 Fortran subroutine 'init'.

    Parameters:
        - dsi: list or array of grain diameters per fraction (m) - see also calcSedFracs.py
        - d50: bulk median grain size (m)
        - del_rho: relative density difference (rhos - rhow) / rhow (scalar or array over time)
        - g: gravitational acceleration (m/s^2)
        - nu: kinematic viscosity of water (m^2/s) (scalar or array over time)
        - ns: number of fractions
        - RMob, d10: parameters needed for Dsus calculation when ns=1 (RMob can be scalar or array over time)
        - method: 'VanRijn' or 'Soulsby'
        - overrideDsus: Optional flag to reproduce D-MOR, where for VR2007 Dsus = D50*facDsus. 
                        For VR1993 it is possible to override this , but apparently not for VR2007
        - facDsus: optional factor for Ds when computing from D50. Van Rijn recommends 0.6 - 1.0 (D-Morphology User Manual; Van Rijn 1993)

    Returns:
        - wsi: array of fall velocities per fraction (m/s) with shape (ns, ntimes)
        - wsb: fall velocity of bed material (m/s) with shape (ntimes,)
        - Dstari: dimensionless particle size per fraction with shape (ns, ntimes)
        - Dstar: dimensionless particle size for median grain size with shape (ntimes,)
        - wss: fall velocity of suspended sediment (m/s) with shape (ntimes,) if ns == 1, else None
    """

    # Reference sizes (in meters)
    dclay = 0.000008 # silt/clay boundary
    dsilt = 0.000032 # coarse/fine silt boundary
    dsand = 0.000062 # sand/silt boundary
    dgravel = 0.002  # gravel/sand boundary

    # Normalize inputs for vectorized time handling
    dsi = np.asarray(dsi, dtype=float).reshape(ns)
    d50 = float(d50)
    del_rho = np.atleast_1d(np.asarray(del_rho, dtype=float))
    nu = np.atleast_1d(np.asarray(nu, dtype=float))
    RMob = np.atleast_1d(np.asarray(RMob, dtype=float))
    
    # Broadcast time-dependent inputs to common shape
    del_rho, nu, RMob = np.broadcast_arrays(del_rho, nu, RMob)
    nt = del_rho.shape[0]

    wsi = np.zeros((ns, nt), dtype=float)
    Dstari = np.zeros((ns, nt), dtype=float)
    wss = None
    
    if ns<=0:
        raise ValueError(f"nfracs should be at least one, user specified {ns}")

    # Compute dimensionless size for each fraction (vectorized over time)
    factor = (del_rho * g / (nu ** 2)) ** (1.0 / 3.0)  # shape (nt,)
    for i in range(ns):
        dss = dsi[i]
        if dss <= 0.5 * dsilt:
            dss = 0.5 * dsilt
        Dstari[i, :] = dss * factor

    # Dimensionless size for median grain size
    Dstar = d50 * factor
    
    
    #=== SOULSBY ===#
    if method == 'Soulsby':
        # If ns == 1, compute Dsus and wss using Soulsby (vectorized over time)
        if ns == 1:
            if d10 is None:
                raise ValueError("d10 must be provided when ns==1 for Dsus calculation")
            Dsus = calc_Dsus(d10, d50, RMob, dsilt=dsilt)  # shape (nt,)
            Dstar_sus = Dsus * factor
            wss = ws_Soulsby(Dstar_sus, Dsus, nu)
            wsi[0, :] = wss
        else:
            # Compute wsi for each fraction using Soulsby
            for i in range(ns):
                wsi[i, :] = ws_Soulsby(Dstari[i, :], dsi[i], nu)
            Dsus = None
        # Bed material fall velocity
        wsb = ws_Soulsby(Dstar, d50, nu)
    #======#
    
    #=== VAN RIJN ===#
    else:  # Van Rijn method (default)
        # Compute wsi per fraction
        if ns > 1:
            for i in range(ns):
                wsi[i,:] = ws_van_rijn(dsi[i], del_rho, g, nu, dsand, dgravel)
                # dss = dsi[i]
                # if dss <= 0.5 * dsilt:
                #     dss = 0.5 * dsilt

                # if dss < 1.5 * dsand:
                #     ws = (del_rho * g * dss ** 2) / (18.0 * nu)

                # elif dss >= 1.5 * dsand and dss < 0.5 * dgravel:
                #     dsh = 0.01 * g * del_rho * dss ** 3 / (nu ** 2)  # (nt,)
                #     ws = (10.0 * nu / dss) * (np.sqrt(1.0 + dsh) - 1.0)

                # else:
                #     ws = 1.1 * np.sqrt(del_rho * g * dss)

                # wsi[i, :] = ws
                Dsus = None

        # Compute wss if ns == 1 using Dsus
        elif ns == 1:
            if overrideDsus == True:
                print('Replicating D-MOR behavior for diameter of suspended sediment')
                if facDsus == None:
                    raise ValueError("facDsus must be provided if overrideDsus=True")
                Dsus = d50*facDsus
            else:
                if d10 is None:
                    raise ValueError("d10 must be provided when ns==1 for Dsus calculation")
                Dsus = calc_Dsus(d10, d50, RMob, dsilt=dsilt)  # (nt,)
                
            wsi[0,:] = ws_van_rijn(Dsus, del_rho, g, nu, dsand, dgravel)
            # dshh = 0.01 * g * del_rho * Dsus ** 3 / (nu ** 2)
            # wss = np.empty(nt, dtype=float)
            # mask1 = Dsus < 1.5 * dsand
            # mask2 = (Dsus >= 1.5 * dsand) & (Dsus < 0.5 * dgravel)
            # mask3 = Dsus >= 0.5 * dgravel
            # wss[mask1] = (del_rho[mask1] * g * Dsus[mask1] ** 2) / (18.0 * nu[mask1])
            # wss[mask2] = (10.0 * nu[mask2] / Dsus[mask2]) * (np.sqrt(1.0 + dshh[mask2]) - 1.0)
            # wss[mask3] = 1.1 * np.sqrt(del_rho[mask3] * g * Dsus[mask3])
            # wsi[0, :] = wss


        # Bed material fall velocity (Van Rijn)
        wsb = ws_van_rijn(d50, del_rho, g, nu, dsand, dgravel)
        # if d50 <= 1.5 * dsand:
        #     wsb = (del_rho * g * d50 ** 2) / (18.0 * nu)
        # elif d50 > 1.5 * dsand and d50 < 0.5 * dgravel:
        #     d50h = 0.01 * g * del_rho * d50 ** 3 / (nu ** 2)
        #     wsb = (10.0 * nu / d50) * (np.sqrt(1.0 + d50h) - 1.0)
        # else:
        #     wsb = 1.1 * np.sqrt(del_rho * g * d50)
    #======#
    
    
    return wsi, wsb, Dstari, Dstar, wss, Dsus

#%%
# Example to demonstrate soulsby versus van rijn
if __name__ in "__main__":
    import matplotlib.pyplot as plt
    
    # Parameters
    g = 9.81
    rhos = 2650
    rhow = 1000
    nu = 1e-6
    del_rho = (rhos - rhow) / rhow
    RMob = 400  # Mobility parameter < 550 for Dsus calculation
    
    # Grain size range for plotting (in meters)
    grain_sizes = np.logspace(-5, -2, 100)  # from 10 microns to 10 mm
    
    # For multiple fractions case: 3 fractions as factors of grain_sizes array
    fractions_relative = [0.5, 1.0, 2.0]  # fine, median, coarse relative to current size
    
    def run_calc_ws_for_methods(d50, d10, ns=1):
        """
        Calculate wss and wsb for Van Rijn and Soulsby methods over grain_sizes.
        For ns=3 (multiple fractions), returns arrays with shape (len(grain_sizes), ns)
        """
        wss_vr = []
        wss_so = []
        wsb_vr = []
        wsb_so = []
    
        # For multiple fractions, wsi arrays:
        wsi_vr = []
        wsi_so = []
    
        for d in grain_sizes:
            if ns == 1:
                dsi = [d]
                wsi_vr_, wsb_vr_, _, _, wss_vr_, _= calc_ws(dsi=dsi, d50=d, del_rho=del_rho, g=g,
                                                         nu=nu, ns=1,
                                                         RMob=RMob, d10=d10, method='VanRijn')
                wsi_so_, wsb_so_, _, _, wss_so_, _ = calc_ws(dsi=dsi, d50=d, del_rho=del_rho, g=g,
                                                         nu=nu, ns=1,
                                                         RMob=RMob, d10=d10, method='Soulsby')
    
                wss_vr.append(wss_vr_)
                wss_so.append(wss_so_)
                wsb_vr.append(wsb_vr_)
                wsb_so.append(wsb_so_)
    
            else:  # ns == 3 for multiple fractions
                # define fractions around median d50 = d (variable over grain_sizes)
                dsi = np.array([d * f for f in fractions_relative])
                wsi_vr_, wsb_vr_, _, _, _, _ = calc_ws(dsi=dsi, d50=d, del_rho=del_rho, g=g,
                                                    nu=nu, ns=3,
                                                    RMob=RMob, d10=d10, method='VanRijn')
                wsi_so_, wsb_so_, _, _, _, _ = calc_ws(dsi=dsi, d50=d, del_rho=del_rho, g=g,
                                                    nu=nu, ns=3,
                                                    RMob=RMob, d10=d10, method='Soulsby')
    
                wsi_vr.append(wsi_vr_)
                wsi_so.append(wsi_so_)
                wsb_vr.append(wsb_vr_)
                wsb_so.append(wsb_so_)
    
        if ns == 1:
            return (np.array(wss_vr), np.array(wss_so),
                    np.array(wsb_vr), np.array(wsb_so))
        else:
            return (np.array(wsi_vr), np.array(wsi_so),
                    np.array(wsb_vr), np.array(wsb_so))
    
    
    # Run calculations
    # Single fraction results
    wss_vr, wss_so, wsb_vr, wsb_so = run_calc_ws_for_methods(d50=0.0001, d10=0.00005, ns=1)
    
    # Multiple fractions results
    wsi_vr, wsi_so, wsb_vr_multi, wsb_so_multi = run_calc_ws_for_methods(d50=0.0004, d10=0.0001, ns=3)
    
    # Plotting
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    
    # Top-left: wss vs grain size (single fraction)
    axs[0, 0].plot(grain_sizes * 1e6, wss_vr, label='Van Rijn', color='blue')
    axs[0, 0].plot(grain_sizes * 1e6, wss_so, label='Soulsby', color='orange')
    axs[0, 0].set_xscale('log')
    axs[0, 0].set_xlabel('Grain size (μm)')
    axs[0, 0].set_ylabel('Suspended fall velocity wss (m/s)')
    axs[0, 0].set_title('Suspended sediment fall velocity (single fraction)')
    axs[0, 0].legend()
    axs[0, 0].grid(True, which='both', ls='--', alpha=0.5)
    
    # Top-right: wsb vs grain size (single fraction)
    axs[0, 1].plot(grain_sizes * 1e6, wsb_vr, label='Van Rijn', color='blue')
    axs[0, 1].plot(grain_sizes * 1e6, wsb_so, label='Soulsby', color='orange')
    axs[0, 1].set_xscale('log')
    axs[0, 1].set_xlabel('Grain size (μm)')
    axs[0, 1].set_ylabel('Bed sediment fall velocity wsb (m/s)')
    axs[0, 1].set_title('Bed sediment fall velocity (single fraction)')
    axs[0, 1].legend()
    axs[0, 1].grid(True, which='both', ls='--', alpha=0.5)
    
    # Bottom-left: wsi vs grain size (multiple fractions)
    linestyles = ['-', '--', ':']
    fraction_labels = ['0.5× median', '1.0× median', '2.0× median']
    
    for i in range(3):
        axs[1, 0].plot(grain_sizes * 1e6, wsi_vr[:, i], linestyle=linestyles[i], color='blue', label=f'Van Rijn frac {fraction_labels[i]}')
        axs[1, 0].plot(grain_sizes * 1e6, wsi_so[:, i], linestyle=linestyles[i], color='orange', label=f'Soulsby frac {fraction_labels[i]}')
    
    axs[1, 0].set_xscale('log')
    axs[1, 0].set_xlabel('Grain size (μm)')
    axs[1, 0].set_ylabel('Fall velocity per fraction wsi (m/s)')
    axs[1, 0].set_title('Fall velocities per fraction (multiple fractions)')
    axs[1, 0].legend(fontsize='small', ncol=2)
    axs[1, 0].grid(True, which='both', ls='--', alpha=0.5)
    
    # Bottom-right: wsb vs grain size (multiple fractions)
    axs[1, 1].plot(grain_sizes * 1e6, wsb_vr_multi, label='Van Rijn', color='blue')
    axs[1, 1].plot(grain_sizes * 1e6, wsb_so_multi, label='Soulsby', color='orange')
    axs[1, 1].set_xscale('log')
    axs[1, 1].set_xlabel('Grain size (μm)')
    axs[1, 1].set_ylabel('Bed sediment fall velocity wsb (m/s)')
    axs[1, 1].set_title('Bed sediment fall velocity (multiple fractions, no change)')
    axs[1, 1].legend()
    axs[1, 1].grid(True, which='both', ls='--', alpha=0.5)
    
    plt.tight_layout()
    plt.show()

    #%% Check on travel distance resulting from fall velocity
    depths = np.arange(0.25, 10.25, 0.25)  
    flowvelocities = np.arange(0.1, 1.6, 0.1)

    d50 = 150e-6

    # Calculate fall velocity for d50 using Van Rijn
    wsb = ws_van_rijn(d50, np.atleast_1d(del_rho), g, np.atleast_1d(nu), dsand=0.000062, dgravel=0.002)
    print(f"Fall velocity for d50={d50*1e6:.1f} μm: {wsb[0]:.6f} m/s")

    # Calculate travel distance for each depth and flow velocity
    travel_distance = np.empty((len(depths), len(flowvelocities)), dtype=float)
    for i, depth in enumerate(depths):
        for j, flow_velocity in enumerate(flowvelocities):
            # Residence timescale as a spatial scale: distance travelled by water parcel before sediment settles
            travel_distance[i, j] = flow_velocity * depth / wsb[0]  # in seconds

    # Plot residence timescale as a heatmap
    plt.figure(figsize=(10, 6))
    plt.imshow(travel_distance, aspect='auto', origin='lower',
               extent=[flowvelocities[0], flowvelocities[-1], depths[0], depths[-1]],
               cmap='viridis')
    plt.colorbar(label='Distance travelled (m)')
    plt.xlabel('Flow velocity (assumed depth-uniform) (m/s)')
    plt.ylabel('Depth (m)')
    plt.title('Distance travelled by particle entrained to top of water column')
    plt.show()
