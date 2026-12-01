# -*- coding: utf-8 -*-
"""
Created on Fri May  1 15:58:18 2026

@author: Thomas Veerman

Functions for handling velocity profile input in the TR2004 model.

When velocity profiles are supplied as input instead of depth-averaged velocities
(velo_prof_input = True, default = False in TR2004), two functions are used:

  1. validate_velocity      – ensures exactly one of (Ur/Vr) or (U1/V1) is provided.
  2. process_velocity_profile – three-step pipeline called after aR is known:
       a. Regrid the input profile from its native z-grid onto the log-spaced sigma
          grid used by the concentration solver (anchored at aR near the bed).
       b. (Optional, recomp_nearbot_velo=True) Replace output z-levels below the
          center of the lowest input layer with a log profile. Manning n
          (velo_prof_inp_rough) gives the roughness length z0; the profile is
          anchored at the velocity of the lowest input layer center. Limiting the
          correction to below the anchor guarantees a seamless join (the log
          profile equals the interpolated profile exactly at the anchor) and
          prevents the correction from overshooting the velocity of the next layer.
       c. Compute depth-averaged Ur/Vr from the corrected, regridded profile
          (returned in the dict for diagnostics; not used to overwrite the
          values in data['Ur']/data['Vr'], which reflect the midpoint-rule
          estimate used throughout the bulk calculations).
"""

import numpy as np
from scipy.interpolate import interp1d

# Forward-compat: numpy >=2.0 renamed np.trapz to np.trapezoid
if not hasattr(np, 'trapz') and hasattr(np, 'trapezoid'):
    np.trapz = np.trapezoid


def validate_velocity(Ur, Vr, U1, V1):
    """
    Prevents simultaneous user input for both depth-averaged and depth-resolved velocity.
    Exactly one of the two pairs (Ur, Vr) or (U1, V1) must be provided.
    """
    ur_vr_none = Ur is None and Vr is None
    u1_v1_none = U1 is None and V1 is None

    if ur_vr_none == u1_v1_none:  # both pairs None, or both pairs provided
        raise ValueError(
            "Invalid velocity inputs: either Ur and Vr or U1 and V1 must be "
            "supplied, but not both or neither."
        )
    return True


def process_velocity_profile(U1, V1, zvel, salt, d, aR, iz, nrofsigmalevels, ntimes,
                              Uw1, Vw1, recomp_nearbot_velo=False, velo_prof_inp_rough=None):
    """
    Regrid, (optionally) near-bottom correct, and compute depth-averaged velocity.

    Called in TR2004 after aR and roughness are known, because the output grid is
    anchored at aR. A preliminary Ur/Vr (simple trapz/mean, no near-bottom
    correction) is computed inline in TR2004 before this call for use in bulk
    calculations (roughness, waves, friction).

    Parameters
    ----------
    U1, V1 : array (ntimes, n_input_layers)
        Input velocity on the native z-grid.
    zvel : array (ntimes, n_input_layers)
        Height above bed of each input layer (m).
    salt : array (ntimes, nrofsigmalevels) or (ntimes, n_input_layers)
        Salinity. If shape[1] != zvel.shape[1] (already on output grid), depth-
        uniform salt is assumed and no interpolation is performed.
    d : array (ntimes,)       Water depth (m).
    aR : array (ntimes,)      Reference height above bed (m); first output level.
    iz : array (nrofsigmalevels,)   Sigma level indices 1…nrofsigmalevels.
    nrofsigmalevels : int
    ntimes : int
    Uw1, Vw1 : array (ntimes, nrofsigmalevels)
        Undertow on the output sigma grid (zeros if compute_undertow=False).
    recomp_nearbot_velo : bool, default False
        Replace output z-levels within the lowest input layer with a log profile.
    velo_prof_inp_rough : float or None
        Manning n roughness (s/m^1/3). Required when recomp_nearbot_velo=True.
        Used to derive Nikuradse roughness ks = 12*d / 10^(C/18) where
        C = d^(1/6)/n, then roughness length z0 = ks/30.

    Returns
    -------
    dict with keys:
        'U1_new'   (ntimes, nrofsigmalevels) – regridded (optionally corrected) Ux
        'V1_new'   (ntimes, nrofsigmalevels) – regridded (optionally corrected) Uy
        'salt_new' (ntimes, nrofsigmalevels) – salinity on output grid
        'Uz'       (ntimes, nrofsigmalevels) – U1_new + Uw1 (undertow)
        'Vz'       (ntimes, nrofsigmalevels) – V1_new + Vw1 (undertow)
        'z_new'    (ntimes, nrofsigmalevels) – log-spaced z-grid (m above bed)
        'Ur'       (ntimes,)                 – depth-averaged Ux from corrected profile
        'Vr'       (ntimes,)                 – depth-averaged Uy from corrected profile
    """
    if recomp_nearbot_velo and velo_prof_inp_rough is None:
        raise ValueError(
            "velo_prof_inp_rough (Manning n) must be provided when recomp_nearbot_velo=True."
        )

    # ------------------------------------------------------------------
    # Step 1: Regrid input profile onto log-spaced output sigma grid
    # ------------------------------------------------------------------
    U1_new   = np.full((ntimes, nrofsigmalevels), np.nan)
    V1_new   = np.full((ntimes, nrofsigmalevels), np.nan)
    salt_new = np.full((ntimes, nrofsigmalevels), np.nan)
    z_new    = np.full((ntimes, nrofsigmalevels), np.nan)

    z_new[:, 0] = aR
    salt_on_input_grid = (salt.shape[1] == zvel.shape[1])

    for it in range(ntimes):
        # Log-spaced target grid: fine spacing near bed, coarser near surface
        z_new[it, 1:] = aR[it] * (d[it] / aR[it]) ** (iz[:-1] / (len(iz) - 1))
        
        interp_Uz = interp1d(zvel[it, :], U1[it, :], kind='linear', fill_value='extrapolate')
        interp_Vz = interp1d(zvel[it, :], V1[it, :], kind='linear', fill_value='extrapolate')
        U1_new[it, :] = interp_Uz(z_new[it, :])
        V1_new[it, :] = interp_Vz(z_new[it, :])

        if salt_on_input_grid:
            interp_Salz     = interp1d(zvel[it, :], salt[it, :], kind='linear', fill_value='extrapolate')
            salt_new[it, :] = interp_Salz(z_new[it, :])
        else:
            salt_new[it, :] = salt[it, 0]  # depth-uniform — no interpolation needed

    # ------------------------------------------------------------------
    # Step 2 (conditional): Near-bottom log profile correction
    # Regridded z-levels within the lowest input layer are replaced by a log
    # profile anchored at the velocity of that layer, using input Manning n to
    # derive the roughness length z0.
    # ------------------------------------------------------------------
    if recomp_nearbot_velo:
        n = float(np.asarray(velo_prof_inp_rough).flat[0])
        for it in range(ntimes):
            z_bot_ctr = zvel[it, 0]   # center of lowest input layer — log anchor and correction limit

            # Roughness length from Manning n (Manning-Chézy → Nikuradse → z0)
            C  = d[it] ** (1.0 / 6.0) / n           # Chézy coefficient (m^0.5/s)
            ks = 12.0 * d[it] / 10.0 ** (C / 18.0)  # Nikuradse roughness height (m)
            z0 = ks / 30.0                           # roughness length (m)

            if z0 >= z_bot_ctr:
                # z0 ≥ layer center: log profile ill-defined at anchor point.
                # This can occur in near-dry intertidal cells with a very thin bottom layer
                # or a very high input Manning n. Skip the correction; the regridded profile
                # from Step 1 is retained unchanged.
                continue

            # Output points at or below z0 → U = 0
            below_z0 = z_new[it, :] <= z0
            if np.any(below_z0):
                U1_new[it, below_z0] = 0.0
                V1_new[it, below_z0] = 0.0

            # Apply log profile only between z0 and z_bot_ctr.
            # At z_bot_ctr the log profile equals U1[it, 0] exactly (by construction)
            within_bot = (z_new[it, :] < z_bot_ctr) & (z_new[it, :] > z0)
            if not np.any(within_bot):
                continue

            # Apply log profile within lower half of bottom layer
            log_scale = np.log(z_new[it, within_bot] / z0) / np.log(z_bot_ctr / z0)
            U1_new[it, within_bot] = U1[it, 0] * log_scale
            V1_new[it, within_bot] = V1[it, 0] * log_scale

    # ------------------------------------------------------------------
    # Step 3: Depth-averaged velocities from the (corrected) regridded profile
    # ------------------------------------------------------------------
    Ur = np.full(ntimes, np.nan, dtype=float)
    Vr = np.full(ntimes, np.nan, dtype=float)
    for it in range(ntimes):
        Ur[it] = np.trapz(U1_new[it, :], z_new[it, :]) / d[it]
        Vr[it] = np.trapz(V1_new[it, :], z_new[it, :]) / d[it]

    Uz = U1_new + Uw1
    Vz = V1_new + Vw1

    return {
        'U1_new':   U1_new,
        'V1_new':   V1_new,
        'salt_new': salt_new,
        'Uz':       Uz,
        'Vz':       Vz,
        'z_new':    z_new,
        'Ur':       Ur,
        'Vr':       Vr,
    }


# =============================================================================
# Example
# =============================================================================
if __name__ == '__main__':
    import matplotlib.pyplot as plt

    # ------------------------------------------------------------------
    # DWSM-FM model data — Marsdiep inlet
    # Layers are ordered bottom to top, zvel is height above bed (m).
    # ------------------------------------------------------------------

    # x-velocity [m/s], shape (13, 10)
    U1_r = np.array([
        [-0.783623,  -0.919314,  -0.999167,  -1.060613,  -1.113988,  -1.163747,  -1.212627,  -1.263201,  -1.320978,  -1.390834  ],  # 00:00
        [-0.724146,  -0.849369,  -0.923419,  -0.980335,  -1.029161,  -1.073274,  -1.114503,  -1.153682,  -1.191105,  -1.226395  ],  # 01:00
        [-0.585634,  -0.690104,  -0.753554,  -0.802802,  -0.844772,  -0.88181,   -0.914713,  -0.9435,    -0.96701,   -0.981952  ],  # 02:00
        [-0.3979,    -0.472251,  -0.520134,  -0.558994,  -0.593278,  -0.624484,  -0.65309,   -0.678703,  -0.699834,  -0.708065  ],  # 03:00
        [ 0.334106,   0.347493,   0.32179,    0.290091,   0.256513,   0.222423,   0.188752,   0.159176,   0.158594,   0.19139   ],  # 04:00
        [ 1.011578,   1.205501,   1.32199,    1.41036,    1.488294,   1.564776,   1.620235,   1.635145,   1.644309,   1.696979  ],  # 05:00
        [ 1.012942,   1.203721,   1.30957,    1.377912,   1.424802,   1.458381,   1.483421,   1.503047,   1.519637,   1.537514  ],  # 06:00
        [ 0.704678,   0.839704,   0.914901,   0.964186,   0.999023,   1.025023,   1.045488,   1.062651,   1.07875,    1.100277  ],  # 07:00
        [ 0.458628,   0.55487,    0.611282,   0.649897,   0.678062,   0.699019,   0.714188,   0.725613,   0.739432,   0.77936   ],  # 08:00
        [ 0.272221,   0.335384,   0.375071,   0.405689,   0.42647,    0.434803,   0.444358,   0.460786,   0.488447,   0.54139   ],  # 09:00
        [-0.1268,    -0.114569,  -0.087316,  -0.075927,  -0.086009,  -0.105859,  -0.130964,  -0.161982,  -0.187202,  -0.139207  ],  # 10:00
        [-0.50765,   -0.623779,  -0.735291,  -0.840237,  -0.906682,  -0.952647,  -0.98128,   -0.977975,  -0.948883,  -0.923746  ],  # 11:00
        [-0.75249,   -0.882976,  -0.958501,  -1.015934,  -1.065843,  -1.113309,  -1.162458,  -1.218855,  -1.298593,  -1.377092  ],  # 12:00
    ])

    # Layer-centre heights above bed [m], shape (13, 10)
    zvel_r = np.array([
        [1.6486, 4.9458, 8.2429, 11.5401, 14.8373, 18.1345, 21.4316, 24.7288, 28.026,  31.3232],  # 00:00
        [1.637,  4.911,  8.185,  11.459,  14.733,  18.007,  21.281,  24.555,  27.829,  31.103 ],  # 01:00
        [1.6289, 4.8867, 8.1446, 11.4024, 14.6602, 17.918,  21.1758, 24.4337, 27.6915, 30.9493],  # 02:00
        [1.6273, 4.8819, 8.1365, 11.3911, 14.6456, 17.9002, 21.1548, 24.4094, 27.664,  30.9186],  # 03:00
        [1.6587, 4.9762, 8.2937, 11.6112, 14.9286, 18.2461, 21.5636, 24.8811, 28.1985, 31.516 ],  # 04:00
        [1.6894, 5.0682, 8.4471, 11.8259, 15.2047, 18.5835, 21.9623, 25.3412, 28.72,   32.0988],  # 05:00
        [1.691,  5.073,  8.455,  11.837,  15.219,  18.6011, 21.9831, 25.3651, 28.7471, 32.1291],  # 06:00
        [1.6928, 5.0784, 8.4639, 11.8495, 15.2351, 18.6206, 22.0062, 25.3918, 28.7773, 32.1629],  # 07:00
        [1.6948, 5.0845, 8.4741, 11.8637, 15.2534, 18.643,  22.0326, 25.4223, 28.8119, 32.2016],  # 08:00
        [1.6925, 5.0774, 8.4623, 11.8472, 15.2321, 18.617,  22.002,  25.3869, 28.7718, 32.1567],  # 09:00
        [1.6855, 5.0566, 8.4276, 11.7987, 15.1697, 18.5408, 21.9118, 25.2829, 28.6539, 32.025 ],  # 10:00
        [1.6686, 5.0058, 8.3429, 11.6801, 15.0173, 18.3544, 21.6916, 25.0288, 28.366,  31.7031],  # 11:00
        [1.6507, 4.9521, 8.2535, 11.5549, 14.8562, 18.1576, 21.459,  24.7604, 28.0618, 31.3632],  # 12:00
    ])

    # Water depth [m], shape (13,)
    wd_r = np.array([32.9718, 32.74,   32.5782, 32.5459, 33.1747, 33.7882,
                     33.8201, 33.8557, 33.8964, 33.8492, 33.7105, 33.3717, 33.0139])

    aR_real          = 0.05    # Van Rijn reference height (m)
    n_mann_real      = 0.027   # Manning n for near-bottom log correction (s/m^1/3)
    nrofsigmalevels2 = 50

    ntimes_r  = U1_r.shape[0]
    V1_r      = np.zeros_like(U1_r)
    aR_r      = np.full(ntimes_r, aR_real)
    iz_r      = np.arange(1, nrofsigmalevels2 + 1, dtype=float)
    Uw1_r     = np.zeros((ntimes_r, nrofsigmalevels2))
    Vw1_r     = np.zeros_like(Uw1_r)
    # Salinity not displayed; use depth-uniform placeholder (required by interface)
    salt_r    = np.full((ntimes_r, U1_r.shape[1]), 30.0)

    out_plain_r = process_velocity_profile(
        U1_r, V1_r, zvel_r, salt_r, wd_r, aR_r,
        iz_r, nrofsigmalevels2, ntimes_r, Uw1_r, Vw1_r,
    )
    out_corr_r = process_velocity_profile(
        U1_r, V1_r, zvel_r, salt_r, wd_r, aR_r,
        iz_r, nrofsigmalevels2, ntimes_r, Uw1_r, Vw1_r,
        recomp_nearbot_velo=True,
        velo_prof_inp_rough=n_mann_real,
    )

    # Pick time step with the largest bottom-layer |U| for the plot
    it_r           = int(np.argmax(np.abs(U1_r[:, 0])))
    z_bot_ctr_r    = zvel_r[it_r, 0]
    U_inp_bot_r    = U1_r[it_r, 0]
    z_dense_r      = np.logspace(np.log10(aR_real), np.log10(wd_r[it_r]), 200)
    z0_r           = 12.0 * wd_r[it_r] / 10.0 ** ((wd_r[it_r] ** (1.0/6.0) / n_mann_real) / 18.0) / 30.0
    U_anch_r       = U_inp_bot_r * np.log(z_dense_r / z0_r) / np.log(z_bot_ctr_r / z0_r)
    # Van Veen (1937): u = A * h^(1/5.2); A anchored at layer-centre value
    U_vanveen_r    = U_inp_bot_r * (z_dense_r / z_bot_ctr_r) ** (1.0 / 5.2)

    # Midpoint-rule depth-average of input profile — matches TR2004 preliminary block
    z_bounds_r  = np.concatenate([[0], (zvel_r[it_r, :-1] + zvel_r[it_r, 1:]) / 2.0, [wd_r[it_r]]])
    dz_r        = np.diff(z_bounds_r)
    Ur_inp_r    = np.sum(U1_r[it_r] * dz_r) / wd_r[it_r]

    fig2, ax2 = plt.subplots(figsize=(5, 7))
    ax2.plot(U_anch_r, z_dense_r,
             'k:', lw=1.5, label=f'Log shape from Manning n={n_mann_real}, anchored at input')
    ax2.plot(U_vanveen_r, z_dense_r,
             'm:', lw=1.5, label='Van Veen (1937): u ∝ h^(1/5.2), anchored at input')
    ax2.plot(U1_r[it_r], zvel_r[it_r],
             'ko', ms=6, label=f'Input: 10 z-layers  (Marsdiep_007, t={it_r}) (Ur={Ur_inp_r:.3f} m/s)')
    ax2.plot(out_plain_r['U1_new'][it_r], out_plain_r['z_new'][it_r],
             'b-', lw=1.2, label=f'Regridded, no correction  (Ur={out_plain_r["Ur"][it_r]:.3f} m/s)')
    ax2.plot(out_corr_r['U1_new'][it_r], out_corr_r['z_new'][it_r],
             'r--', lw=1.5, label=f'Regridded + log correction (Ur={out_corr_r["Ur"][it_r]:.3f} m/s)')
    ax2.axhline(z_bot_ctr_r, color='grey', ls=':', lw=1,
                label=f'Bot. layer centre z = {z_bot_ctr_r:.2f} m')
    ax2.set_xlabel('U (m/s)')
    ax2.set_ylabel('z above bed (m)')
    ax2.set_title(f'Marsdiep_007 — x-velocity (t={it_r})')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()