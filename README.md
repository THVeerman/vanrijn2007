# vanrijn2007
Python implementation of TR2004 (Van Rijn, 2007) sediment transport model. Basis for the model was the original Fortran code by Leo van Rijn.

List of differences between original and this implementation:

  -Added option for different fall velocity formulation (Soulsby, 1997)  
  -Added option for different Shield's curve (Soulsby, 1997)  
  -Improved numerical scheme for vertical concentration profile  
  -More robust wave number computation. Original model failed if waves could not propagate against the current.  
  -Added option to input either depth-averaged velocity or velocity profiles (such as from ADCP data)  
  -Added option to compute simplified undertow inside the model. This only accounts for breaker dissipation, roller is not included as the model is 1DV.

