# Author: Thomas Veerman - Utrecht University
# Date created: 07-03-2025

import numpy as np

def ShieldsCurveSoulsby(Dstar):
    
    """Critical Shield's stress curve based on Soulsby & Whitehouse in Soulsby (1997, p105)
    
    Input: Dstar = Dimensionless grain size [-]
    Output: Theta_cr = Critical Shield's stress [-]"""
    
    # Old formula (Soulsby 1997, Eq 76):
    # Theta_cr = 0.24/D_star + 0.055*(1 - np.exp(-0.02*D_star))
    
    # New formula (Soulsby 1997, Eq 77):
    Theta_cr = 0.3/(1+1.2*Dstar) + 0.055*(1 - np.exp(-0.02*Dstar))

    return Theta_cr