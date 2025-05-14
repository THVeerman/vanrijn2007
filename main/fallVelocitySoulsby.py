# Author: Thomas Veerman - Utrecht University
# Date created: 07-03-2025

def fallVelocitySoulsby(D_star, D50, nu=1e-6):
    
    """Fall velocity based on Soulsby (1997, p134)
    
    Input: 
        D_star  = Dimensionless grain size [-]
        d       = water depth [m]
        nu      = kinematic viscosity of water [m2/s] (default 1e-6)
        
    Output:
        wss     = settling velocity [m/s]
    """
    
    A = 10.36 # calibrated parameter
    wss = nu/D50 * ( (A**2 + 1.049 * D_star**3)**(1/2) - A )
    
    return wss

if "__main__" in __name__:
    
    # Example from Soulsby (1997, p136)
    Dstar = 4.06
    D50 = 0.2*1e-3 # 0.2 mm
    nu = 1.36*1e-6
    
    wss = fallVelocitySoulsby(D_star=Dstar, D50=D50, nu=nu)
    
    print(f'Fall velocity: {wss:.4f} m/s')