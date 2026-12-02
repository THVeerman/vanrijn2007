## Author - Thomas Veerman 
## Project - WadSED  
## Faculty - Geosciences  
## Department - Physical Geography  
## Date (last) - Dec. 1 2026  

------------------------------------------------------------------------------------------------------------ 

## General
=======
This repository contains a standalone Python implementation of the TR2004 (Van Rijn, 2007) sediment transport predictor. 
TR2004 is one of the most commonly used sediment transport models, and is included in modeling software such as Delft3D. 
The main model contained in this repository is based on the original Fortran code by Leo van Rijn and a MATLAB implementation by Bart Grasmeijer.

Before use, read please this file [and Supplement S1 of Veerman et al. (In submission)]

## Installation
============
If using Anaconda prompt:
- Download the vanrijn2007 folder to your local system and navigate to that folder
- conda create --name TR2004_env python=3.12 pip (or another environment name)
- conda activate TR2004_env
- pip install -r requirements.txt

## Folder Structure
================

- vanrijn2007
	-- main
		Main model file (TR2004.py) and function files on which it depends. Some function files also contain examples.
	-- run
		Example runscripts that call the model
	-- validation
		Scripts that compare the Python code to the original TR2004 Fortran code output. Includes and requires a TR2004(.FOR) executable, which was provided by Bart Grasmeijer.

## Description
===========
The model predicts transport in a single spatial point over a full timeseries simultaneously using vectorized operations in 1D(V). It does not have to be called in a time-loop, unless memory is limited.
N.B. this means temporal effects such as settling lag are not included in either the original Fortran model or in this Python version. 
Applicability to transport of very fine sediment (mud) transport is therefore limited. For such use cases a (at least) 2D model is recommended to resolve advection and diffusion.

## Differences with TR2004.FOR
===========================
The model presented here is in many ways similar to the Fortran TR2004 code. Some variables have been renamed, mainly to improve clarity both for myself and potential users.
 
Features added:
  - Added option for different fall velocity formulation (Soulsby, 1997)  
  - Added option for different Shield's curve (Soulsby, 1997)  
  - Added option to use the Ruessink wave asymmetry instead of Isobe-Horikawa (Boechat-Albernaz et al. 2019)
  - Simplified and more accurate numerical scheme for solving the concentration profile.
  - More robust implicit solution for wave dispersion. The Fortran model fails (no output) if waves can't propagate against the current.  
  - Added option to input either depth-averaged velocity or velocity profiles (such as from ADCP data or 3D flow simulations)  
  - Added option to compute simplified undertow inside the model. This only accounts for breaker dissipation, the roller cannot be included as the model is 1DV.
  
Features that should be considered BETA:
 - Bedslope effects. The code is present but inactive in TR2004.FOR, and was not tested. See also main/bedslope.py.
 - Ruessink wave asymmetry implementation has not been validated against its Delft3D implementation for equivalence.
 - Salinity that is non-uniform over depth.

Frame of reference:
	The TR2004.FOR works in the frame of reference of the main current, with the directionality of waves and transport always relative to the current. In TR2004.py, a 2D Cartesian frame of reference is adopted, to better align with 2D(H) models and field data, where velocity is commonly a two- or three-element vector.
	So whereas in TR2004.FOR the variable Vr is current-directed and Ur is wave-directed, here Ur and Vr are the x-,y-components of velocity and a new wave-related mean current is introduced to replace Ur. This applies to all velocity variables (depth-averaged, at edge of boundary layer, etc).

## Citation of equations
=====================
An attempt has been made to relate the model equations to their respective literature sources in comment lines.

There are four main sources:
- Van Rijn, L. C. (2007). Unified view of sediment transport by currents and waves. I: Initiation of motion, bed roughness, and bed-load transport. Journal of Hydraulic engineering, 133(6), 649-667.
- Van Rijn, L. C. (2007). Unified view of sediment transport by currents and waves. II: Suspended transport. Journal of hydraulic Engineering, 133(6), 668-689.
- Van Rijn, L. C. (2007). Unified view of sediment transport by currents and waves. III: Graded beds. Journal of Hydraulic Engineering, 133(7), 761-775.
- Van Rijn, L. C. (1993). Principles of sediment transport in rivers, estuaries and coastal seas.

Some equations are only given in the appendix of the 1993 book, which is not freely available online. Other equations are not present in any of these sources, or are formulated differently without comment in TR2004.FOR. Other (mainly numerical) aspects are only present in the code.

## Development background
======================
This software was developed as part of the NWO WadSED project (www.wadsed.nl) in a study of sand transport at the tidal divides in the Dutch Wadden Sea. The Van Rijn 2007 predictor was chosen for its ability to model transport due to combined currents and waves.

TR2004.py was thoroughly checked against the original Fortran program using the validation script. For identical input, both codes give (as near as) identical output. Small differences are attributed to 1) rounding in the Fortran output and 2) motivated differences in numerical schemes (see above).

## Notes for further use and development
=====================================
Running the model is generally fast, as most operations are vectorized. As a result, large matrices are created in the model, which can lead to memory issues. 
For longer timespans, it may be needed to run in time chunks. An example is given in [/vanrijn2007/run/...].

The model is set up as a point model running vectorized over time, which is suited to computing transport over long periods of time in a single point. 
It is also possible to calculate spatial fields but the input must be delivered as column vectors, which take the place of the time dimension. A time loop could then be constructed in a call script.

It would be relatively straightforward to use the main function in a crossshore evolution model, although it is not optimized for this purpose. No provisions have been made for an evolving bed level or sediment advection. 
Undertow should also be extended to include roller dissipation in a crossshore model, or overridden with values from a cross-shore wave model.
A 2D model would also be feasible, but at this level of numerical complexity and computation time, it is recommended instead to use Delft3D or similar modeling software.

Bedslope formulations are included as-is in the Fortran code, meaning that they are present but not active. 
An attempt has been made to translate this to a Cartesian FOR. The effect of activating these equations is not certain, and they are not validated.

Depending on the purpose and available data, a user may wish to add (more) calibration parameters to the model. 

## Generative AI statement
========================
The author (Thomas Veerman) declares that AI tools (GPT5 and Claude Sonnet/Opus) were used in this project to:
	- Translate Fortran and MATLAB code to Python
	- Assist in writing new code
	- Improve commenting and structure
	
All AI-generated code was manually reviewed.

## License
=======
See document LICENCE

## Acknowledgements
================

