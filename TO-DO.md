## TO DO
 - Validate scenarios with non-uniform salinity profiles
 - Add a true no wave scenario that produces valid output. Currently bedload is tied up in intra-wave computation.
 - Add an option to use the Ruessink (2018) (see Boechat-Albernaz, 2019) wave asymmetry method instead of the default Isobe-Horikawa
 - Finish implementation of bedslope effect. This is hardcoded disabled inside the Fortran executable, so recompilation is required for validation
 - Add option do do multiple fractions and validate this
