# vanrijn2007
This repository contains a standalone Python implementation of the TR2004 (Van Rijn, 2007) sediment transport predictor. 
TR2004 is one of the most commonly used sediment transport models, and is included in modeling software such as Delft3D. 
The main model contained in this repository is based on the original Fortran code by Leo van Rijn and a MATLAB implementation by Bart Grasmeijer.

## Description
The model predicts transport in a single spatial point over an entire timeseries simultaneously using vectorized operations in 1D(V). It does not have to be called in a time-loop.
The Fortran program only computes one spatiotemporal instance. 
N.B. this means temporal effects such as settling lag are included in neither the original Fortran model, nor in this Python version. 
Applicability to transport of very fine sediment transport is therefore limited. For such use cases a (at least) 2D model is recommended to resolve advection and diffusion.


## Differences with 'stock' TR2004
The model presented here is in many ways similar to the Fortran TR2004 model. Some variables have been renamed, mainly to improve clarity both for myself and potential users.

Features from TR2004 that are NOT included in the current version of this model:
    -Bed slope effects
    -More than one sediment fraction
  
Features added:
  -Added option for different fall velocity formulation (Soulsby, 1997)  
  -Added option for different Shield's curve (Soulsby, 1997)  
  -Improved numerical scheme for vertical concentration profile using a predictor-corrector scheme 
  -More robust wave number computation. Original model failed if waves could not propagate against the current.  
  -Added option to input either depth-averaged velocity or velocity profiles (such as from ADCP data)  
  -Added option to compute simplified undertow inside the model. This only accounts for breaker dissipation, roller is not included as the model is 1DV.

An important difference between the present package and the Fortran code is the handling of velocity vectors.
The Fortran program works in the frame of reference of the main current, with the directionality of waves and transport always relative to the current.
In this Python package, a 2D Cartesian frame of reference is adopted, to better align with 2D(H) models and field data, where velocity is commonly a two- or three-element vector.
So whereas in Fortran the variable Vr is current-directed and Ur is wave-directed, here Ur and Vr are the x-,y-components of velocity and a new wave-related velocity is introduced to replace Ur. 
This applies to all velocity variables (depth-averaged, at edge of boundary layer, etc).

## Citation of equations
An attempt has been made to relate equations to their respective literature sources.

There are three main sources:
	- Van Rijn, L. C. (2007). Unified view of sediment transport by currents and waves. I: Initiation of motion, bed roughness, and bed-load transport. Journal of Hydraulic engineering, 133(6), 649-667.
	- Van Rijn, L. C. (2007). Unified view of sediment transport by currents and waves. II: Suspended transport. Journal of hydraulic Engineering, 133(6), 668-689.
	- Van Rijn, L. C. (1993). Principles of sediment transport in rivers, estuaries and coastal seas.

Some equations are only given in the 1993 book, which is not freely available online. Other equations are not present in any of these sources, or are formulated differently.

## Development background
This software was developed as part of the NWO WadSED project (www.wadsed.nl) in a study of sand transport at the tidal divides in the Dutch Wadden Sea.
The Van Rijn 2007 predicor was chosen for its ability to model transport due to combined currents and waves.

(more later)

## Generative AI statement
The author (Thomas Veerman) declares that AI tools (ChatGPT) was used in this project to:
	- Translate Fortran and MATLAB code to Python
	- Assist in writing new code
	- Improve commenting and structure
	
All AI-generated code was manually reviewed. Model output was thoroughly validated against the original Fortran program.

## License
See attached document LICENCE

## TO DO
 - Validate scenarios with non-uniform salinity profiles
 - Add a true no wave scenario that produces valid output. Currently bedload is tied up in intra-wave computation.
 - Add an option to use the Ruessink (2018) (see Boechat-Albernaz, 2019) wave asymmetry method instead of the default Isobe-Horikawa

