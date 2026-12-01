"""
Some utility functions for the TR2004 model to ensure proper formatting
"""

import numpy as np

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


def filter_opt(opt_dict:dict, nrofsigmalevels:int, maxlen:int=100):
    
    """
    Running long timeseries will result in large output files. Preserving all input values contributes to this and is likely not necessary.
    This function applies a filter to the items in the OPT dictionary, and prevents them from being saved to output if they are array-likes exceeding specified dimensions.
    
    Activation of this function in the model is controlled by the keyword argument keepextensiveinput
    """
    
    max_shape=(maxlen, nrofsigmalevels)
    
    filtered = {}
    for key, value in opt_dict.items():
        
        # Always keep booleans
        if isinstance(value, bool):             
            filtered[key] = value
            
        # Keep small primitive values
        elif isinstance(value, (int, float, str)):
            filtered[key] = value
            
        # Convert to array to check shape
        elif isinstance(value, (list, tuple, np.ndarray)):
            arr = np.atleast_1d(np.array(value))
            if arr.ndim <= 2 and arr.shape[0] <= max_shape[0] and (arr.shape[1] if arr.ndim > 1 else 1) <= max_shape[1]:
                filtered[key] = value
                
    return filtered