# -*- coding: utf-8 -*-
"""
Created on Thu May 15 15:00:04 2025

@author: Thomas Veerman

NOTE: This work is left unfinished. The bed slope effect code in TR2004.FOR is 
inactive, and not described in the 2007 papers. 

TO DO:
    # Validation check for later: does tanby become positive or negative for downsloping beds?
    # Finish work on utility function to compute local bedslope 
"""

import numpy as np

def bedslope_bx_by(Ur:np.ndarray, Vr:np.ndarray, Cdir_deg:np.ndarray, Sx:np.ndarray, Sy:np.ndarray):
    """
    Vectorized computation of bx and by.
    
    Fortran TR2004 uses slopes parallel and normal to the main current.
    Cartesian Sx,Sy slopes are more common in practical applications.
    
    Comment on bx from Fortran TR2004:
        slope is pos. if velocity is upsloping, bed level to datum increases with positive x-coordinate; 
        slope is negative if velocity is downsloping
    
    Parameters:
    Ur, Vr      : array_like - current velocity components
    Cdir_deg    : array_like - current direction in degrees (0° = north)
    Sx, Sy      : array_like - bed slope components in x and y

    Returns:
    bx       : np.ndarray - slope in direction of current
    by       : np.ndarray - slope normal to current
    """
    
    # Ensure inputs are arrays
    Ur, Vr, Cdir_deg, Sx, Sy = map(np.asarray, (Ur, Vr, Cdir_deg, Sx, Sy))
    
    # Ensure same dimensions
    shapes = {arr.shape for arr in (Ur, Vr, Cdir_deg, Sx, Sy)}
    if len(shapes) > 1:
        raise ValueError(f"Input arrays must have the same shape. Got shapes: {shapes}")
        
    # Unit vectors in current direction
    Cdir_rad = np.deg2rad(Cdir_deg)
    ux = np.sin(Cdir_rad)
    uy = np.cos(Cdir_rad)

    # Normal vectors (perpendicular to current direction)
    nx = -uy
    ny = ux

    # Compute dot products (element-wise)
    bx = Sx * ux + Sy * uy
    by = Sx * nx + Sy * ny

    return bx, by

def tanbx_tanby(bx, by, tol=np.radians(89.5)):
    """
    Tangens of bedslopes bx,by (radians) given as output from bedslope_bx_by
    Returns tanbx (parallel to Cdir) and tanby (normal to Cdir)
    For near vertical slopes, the tangens of the angle becomes near infinite.
    """
    
    bx = np.asarray(bx)
    by = np.asarray(by)

    # Check for values dangerously close to ±90°
    if np.any(np.abs(bx) >= tol) or np.any(np.abs(by) >= tol):
       raise ValueError("bx or by is too close to ±90° (vertical), tangens undefined.")
    
    tanbx = np.tan(bx)
    tanby = np.tan(by)
    
    return tanbx, tanby

def angle_to_north(Ur, Vr):
    """
    Computes direction with respect to north/y-positive from a two-element velocity vector
    """
    
    angle_rad = np.arctan2(Ur, Vr)
    angle_deg = np.degrees(angle_rad)
    
    Cdir = (angle_deg + 360) % 360
    
    return Cdir


def slope_from_regular_grid(bathy:np.ndarray, idx:int, idy:int, gridsize:float):
    """
    Computes local bed slope components (Sx, Sy) from a bathymetric grid.
    Only works for a regular grid.
    
    Parameters:
    bathy    : 2D np.ndarray of elevations (shape: [ny, nx])
    idx, idy : int - indices in the grid to evaluate slope at (center point)
    gridsize : float - grid spacing in meters (assumed uniform in x and y)
    
    Returns:
    Sx, Sy : float - slope components (dz/dx, dz/dy) in x and y directions
    """

    ny, nx = bathy.shape

    if not (1 <= idx < nx - 1 and 1 <= idy < ny - 1):
        raise IndexError("Indices must be within the interior of the grid (not on boundary).")
        # Alternatively, return 0, 0 or return np.nan, np.nan

    Sx = (bathy[idy, idx + 1] - bathy[idy, idx - 1]) / (2 * gridsize)
    Sy = (bathy[idy + 1, idx] - bathy[idy - 1, idx]) / (2 * gridsize)

    return Sx, Sy

# EXAMPLE
if __name__ in "__main__":
    
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D # used indirectly

    def plot_single_vector_and_bed(Sx:float, Sy:float, Ur:float, Vr:float, Cdir_deg:float, z_offset:float=0.1):
        
        """
        3D visualization for checking the main function
        """
        
        # Create grid 
        x = np.linspace(-1, 1, 9)
        y = np.linspace(-1, 1, 9)
        X, Y = np.meshgrid(x, y)
    
        # Create centered planar bed surface: z = Sx * x + Sy * y
        Z_bed = Sx * (X - 0.5) + Sy * (Y - 0.5)
    
        # Compute slope in current direction
        bx, by = bedslope_bx_by(Ur, Vr, Cdir_deg, Sx, Sy)
        Cdir_rad = np.deg2rad(Cdir_deg)
        uvec = np.array([np.sin(Cdir_rad), np.cos(Cdir_rad)])
        
        # Unit vectors in current direction
        ux = np.sin(Cdir_rad)
        uy = np.cos(Cdir_rad)

        # Normal vectors (perpendicular to current direction)
        nx = -uy
        ny = ux
    
        # Compute surface height at origin
        Z0 = -0.5*Sx +  -0.5*Sy

        # Set up 3D plot
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
    
        # Plot sloping bed surface
        ax.plot_surface(X, Y, Z_bed, cmap='terrain', alpha=0.5, edgecolor='none')
    
        # Plot current vector at z_offset above the bed
        ax.quiver(0, 0, Z0 + z_offset,
                  Ur, Vr, 0,
                  color='blue', linewidth=2, arrow_length_ratio=0.05, label='Velocity (Ur, Vr)')
    
        # Plot slope components from surface
        ax.quiver(0, 0, Z0,
                  1, 0, Sx,
                  color='black', arrow_length_ratio=0.05, label='Slope in X (dz/dx)')
        ax.quiver(0, 0, Z0,
                  0, 1, Sy,
                  color='black', arrow_length_ratio=0.05, label='Slope in Y (dz/dy)')
        
        # Plot bx, by
        ax.quiver(0, 0, Z0,
                  uvec[0], uvec[1], bx,
                  color='red', arrow_length_ratio=0.05, label='Slope in current dir (bx)')
        ax.quiver(0, 0, Z0,
                  nx, ny, by,
                  color='green', arrow_length_ratio=0.05, label='Slope normal to current dir (by)')
    
        # Configure plot view and limits
        fontsize=13
        ax.set_xlim([-1, 1])
        ax.set_ylim([-1, 1])
        ax.set_zlim([Z_bed.min() - 0.05, Z_bed.max() + 0.15])
        ax.set_xlabel("X", fontsize=fontsize)
        ax.set_ylabel("Y", fontsize=fontsize)
        ax.set_zlabel("Elevation", fontsize=fontsize)
        ax.set_title("3D Visualization: Sloping Bed and Velocity Vector")
        ax.view_init(elev=25, azim=235)
        ax.legend(loc="upper left")
        plt.tight_layout()
        plt.show()    
    
    # Run examples
    Sx = -0.04
    Sy = -0.02
    Ur = 0.5
    Vr = 0.25
    Cdir = angle_to_north(Ur, Vr) # degrees from north
    bx, by = bedslope_bx_by(Ur, Vr, Cdir, Sx, Sy)
    print(f"bx: {bx} \nby: {by}")
    plot_single_vector_and_bed(Sx, Sy, Ur, Vr, Cdir)
    
    Sx = -0.04
    Sy = 0
    Ur = 0.5
    Vr = 0.25
    Cdir = angle_to_north(Ur, Vr) # degrees from north
    bx, by = bedslope_bx_by(Ur, Vr, Cdir, Sx, Sy)
    print(f"bx: {bx} \nby: {by}")
    plot_single_vector_and_bed(Sx, Sy, Ur, Vr, Cdir)
    
    x = np.linspace(-1, 1, 9)
    y = np.linspace(-1, 1, 9)
    X, Y = np.meshgrid(x, y)
    Z_bed = Sx * (X - 0.5) + Sy * (Y - 0.5)
    gridsize = [x[1] - x[0]]