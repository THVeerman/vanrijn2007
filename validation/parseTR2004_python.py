# -*- coding: utf-8 -*-
"""
Created on Thu Feb  5 12:27:24 2026

@author: Thomas Veerman
"""

def find_keys_from_shape(data, target_shape, timedim):
   """
   Slice output dict data from TR2004.py based on dimensions, and take the first timeseries value only
   """
   # e.g. target_shape = (1, 2)
   # timedim = 1 -> two timesteps, only take the first

   matching_keys = [
       k for k, v in data.items()
       if hasattr(v, "shape") and v.shape == target_shape]
   
   # Select only the keys with target shape and cut time dimension from data
   data_without_time_dim = {}
   for k in matching_keys:
       v = data[k]
       # data_without_time_dim[k] = np.squeeze(v, axis=timedim)
       # Build an index that selects the first element along timedim
       idx = [slice(None)] * v.ndim
       idx[timedim] = 0

       data_without_time_dim[k] = v[tuple(idx)]

       
   return matching_keys, data_without_time_dim


def parse_tr2004_python(data):
 
   """
   To check that indexing works properly, the validation script runs two 
   identical timesteps, of which we only take the first for parsing.
   """
   
   NS = data['OPT']['nfracs']
   NT = len(data['OPT']['Times'])
   NZ = data['OPT']['nrofsigmalevels']
     
   # Variables to read which are in shape (time,)
   keys_nt, data_nt = find_keys_from_shape(data, target_shape=(NT,), timedim=0)
   
   # Variables to read which are in shape (fracs, time)
   keys_ns_nt, data_ns_nt = find_keys_from_shape(data, target_shape=(NS,NT), timedim=1)
   
   # Variables to read which are in shape (time,levels)
   keys_nt_nz, data_nt_nz = find_keys_from_shape(data, target_shape=(NT,NZ), timedim=0)
   
   # Variables to read which are in shape (fracs,time,levels)
   keys_ns_nt_nz, data_ns_nt_nz = find_keys_from_shape(data, target_shape=(NS,NT,NZ), timedim=1)
   
   # Save profiles to new dict
   profiles = {}
   for key in keys_nt_nz:
      profiles[key] = data_nt_nz[key]
   # Save profiles of per-fraction variables
   for key in keys_ns_nt_nz:
      profiles[key] = data_ns_nt_nz[key]        
   
   # Save single values to new dict
   sv = {}
   for key in keys_nt:
      sv[key] = data_nt[key]
   # Save profiles of per-fraction variables
   for key in keys_ns_nt:
      sv[key] = data_ns_nt[key] 

   return sv, profiles

   

   
   
   
   
   