# -*- coding: utf-8 -*-
"""
TR2004 FORTRAN output parsers (single- and multi-fraction).

Two entry points:
 - parse_tr2004_fortran_sf(path): parse single-fraction output into
   (single_values: dict, profiles: dict)
 - parse_tr2004_fortran_mf(path): parse multi-fraction output into
   (single_values: dict, profiles: dict)

Both functions return two dictionaries:
 - single_values: all scalar items and structured per-fraction data (for MF)
 - profiles: arrays for the vertical profiles table
"""

import re
from typing import Dict, List, Tuple
import numpy as np


# Mapping of full transport descriptions to user-defined abbreviations.
NAME_MAP: Dict[str, str] = {
	# Bed load block (all fractions)
	"NET GRAIN BED SHEAR STRESS VECTOR    (N/M2)": "TAUCWEvec",
	"ANGLE BETWEEN CURRENT DIR. AND STRESS VECTOR": "Phi_Cdir_TAUCWE",
	"BED LOAD TRANSPORT VECTOR            (KG/SM)": "Qb",
	"ANGLE BETWEEN CURRENT DIR. AND B.L.TR. VECTOR": "Phi_Cdir_Qb",
	"ANGLE BETWEEN B.L.TR.VECTOR AND WAVE DIRECTION": "Phi_Qb_Wdir",
	"BED L. TRANSP.COMPONENT IN CURR. DIR.(KG/SM)": "Qb_Cdir",
	"BED L. TRANSP.COMPONENT IN WAVE DIR. (KG/SM)": "Qb_Wdir",

	# Suspended load block (all fractions)
	"SUSPENDED LOAD TRANSPORT VECTOR      (KG/SM)": "Qs", # already includes Qsasym
	"ANGLE BETWEEN CURRENT DIR. AND S.L.TR. VECTOR": "Phi_Cdir_Qs",
	"ANGLE BETWEEN S.L.TR.VECTOR AND WAVE DIRECTION": "Phi_Qs_Wdir",
	"SUSP. L. TR. COMPONENT IN CURR. DIR. (KG/SM)": "Qs_Cdir", # does not include Qsasym component
	"SUSP. L. TR. IN WAVE DIR.incl. asym.tr.(KG/SM)": "Qs_Qsasym_Wdir",
	"SUSP. L. TR. IN WAVE DIR due to asymm  (KG/SM)": "Qsasym_Wdir",
	# Total load block (all fractions)
	"TOTAL LOAD TRANSPORT VECTOR           (KG/SM)": "Qtot",
	"ANGLE BETWEEN CURRENT DIR. AND T.L.TR.VECTOR": "Phi_Cdir_Qtot",
	"ANGLE BETWEEN T.L.TR.VECTOR AND WAVE DIRECTION": "Phi_Qtot_Wdir",
	"TOTAL L. TR. COMPONENT IN CURRENT DIR.(KG/SM)": "Qtot_Cdir",
	"TOTAL L. TR. COMPONENT IN WAVE DIR.   (KG/SM)": "Qtot_Wdir",
}

# Normalized mapping for robust descriptor matching (collapse whitespace to reduce sensitivity to extra spaces)
def _normalize_desc(desc: str) -> str:
	return " ".join(desc.strip().split())

def _build_normalized_name_map() -> Dict[str, str]:
	return { _normalize_desc(k): v for k, v in NAME_MAP.items() if v }

_NAME_MAP_NORM: Dict[str, str] = _build_normalized_name_map()


def _to_float(s: str) -> float:
	"""Robust float parser for FORTRAN-style numbers (e.g., 0.1926E+02, .45915E-02)."""
	s = s.strip()
	# Remove any stray characters (e.g., leading '=')
	s = s.lstrip('=')
	# Replace multiple spaces with a single space
	s = re.sub(r"\s+", "", s)
	# Convert comma decimal if ever present
	s = s.replace(',', '.')
	return float(s)


def _read_text(path: str) -> str:
	with open(path, 'r', encoding='utf-8', errors='ignore') as f:
		txt = f.read()
	# Normalize newlines and strip form-feed/page breaks
	txt = txt.replace('\r\n', '\n').replace('\r', '\n')
	txt = txt.replace('\x0c', '\n')  # form feed
	return txt


def _parse_input_section(text: str) -> Dict[str, float]:
	"""Parse key INPUT variables found near the top of the file."""
	sv: Dict[str, float] = {}

	# Generic helper for tokens with value on next line
	def grab_nextline_value(token: str) -> None:
		m = re.search(rf"^\s*{re.escape(token)}\s*=.*?\n\s*([-.0-9E+]+)", text, re.MULTILINE)
		if m:
			sv[token] = _to_float(m.group(1))

	for tok in ["HD", "VR", "UR", "HS", "TP", "PHI", "NS", "D10", "D50", "D90",
				"PCLAY", "FCR", "TE", "SA"]:
		grab_nextline_value(tok)

	# Special: roughness type line without explicit token pre '='
	m = re.search(r"^\s*TYPE OF\s+ROUG?HNESS.*?\n\s*([-.0-9E+]+)", text, re.MULTILINE)
	if m:
		sv["roughness_type"] = _to_float(m.group(1))

	return sv


def _parse_physical_parameters(text: str) -> Dict[str, float]:
	"""Parse the PHYSICAL PARAMETERS block with tokens and trailing values on the same line."""
	sv: Dict[str, float] = {}
	# Lines of the form:
	# NAME  = description [ unit ] value
	for m in re.finditer(r"^\s*([A-Za-z][A-Za-z0-9]*?)\s*=.*?\]\s*([-.0-9E+]+)\s*$",
						 text, re.MULTILINE):
		key = m.group(1).strip()
		val = _to_float(m.group(2))
		sv[key] = val

	# Some lines list tokens without brackets (rare); catch a few common ones:
	for m in re.finditer(r"^\s*([A-Za-z][A-Za-z0-9]*?)\s*=\s*([-.0-9E+]+)\s*$", text, re.MULTILINE):
		key = m.group(1).strip()
		val = _to_float(m.group(2))
		# Avoid overwriting if already captured with bracketed formats unless identical
		if key not in sv:
			sv[key] = val

	return sv


def _extract_descriptor_and_value(line: str) -> Tuple[str, float]:
	"""Return (descriptor, value) for lines like 'DESC ... = <value>'."""
	if "=" not in line:
		return "", float('nan')
	parts = line.split("=", 1)
	desc = parts[0].rstrip()
	val = _to_float(parts[1])
	return desc, val


def _update_named_values_from_block(block_text: str, out: Dict[str, float], suffix: str = "") -> None:
	"""Update 'out' with all named values in the given block using NAME_MAP and optional suffix."""
	for ln in block_text.splitlines():
		ln = ln.strip()
		if not ln or ln.startswith("("):
			continue
		if "=" not in ln:
			continue
		desc, val = _extract_descriptor_and_value(ln)
		if not desc:
			continue
		# Use normalized mapping when provided; otherwise keep full descriptor as key
		desc_norm = _normalize_desc(desc)
		key_base = _NAME_MAP_NORM.get(desc_norm, desc)
		key = f"{key_base}{suffix}" if suffix else key_base
		out[key] = val


def _parse_global_transport_blocks(text: str) -> Dict[str, float]:
	"""Parse the 1/2/3 transport blocks: bed, suspended, total (all fractions) with descriptor-based keys."""
	sv: Dict[str, float] = {}

	def slice_block(start_pattern: str, end_patterns: List[str]) -> str:
		ms = re.search(start_pattern, text, re.MULTILINE)
		if not ms:
			return ""
		start_idx = ms.start()
		search_from = ms.end()
		end_idx = None
		for ep in end_patterns:
			me = re.search(ep, text[search_from:], re.MULTILINE)
			if me:
				end_idx = search_from + me.start()
				break
		return text[start_idx:end_idx] if end_idx is not None else text[start_idx:]

	bed_blk = slice_block(r"^\s*1\.\s*BED LOAD TRANSPORT.*$", [r"^\s*2\.\s*SUSPENDED LOAD TRANSPORT"])
	if bed_blk:
		_update_named_values_from_block(bed_blk, sv)

	susp_blk = slice_block(r"^\s*2\.\s*SUSPENDED LOAD TRANSPORT.*$", [r"^\s*3\.\s*TOTAL LOAD TRANSPORT"])
	if susp_blk:
		_update_named_values_from_block(susp_blk, sv)

	tot_blk = slice_block(r"^\s*3\.\s*TOTAL LOAD TRANSPORT.*$", [r"^\s*BED FORM HEIGHT", r"^\s*PROFILES", r"^\s*4\.\s*", r"^\s*$"])
	if tot_blk:
		_update_named_values_from_block(tot_blk, sv)

	return sv


def _parse_bedforms(text: str) -> Dict[str, float]:
	"""Parse bed form height/length values (the coastal sea column in provided samples)."""
	sv: Dict[str, float] = {}
	m = re.search(r"BED FORM HEIGHT AND LENGTH.*?(?:\n\n|\Z)", text, re.MULTILINE | re.DOTALL)
	if not m:
		return sv
	blk = m.group(0)

	def capture(label: str, key: str) -> None:
		mm = re.search(rf"{re.escape(label)}\s*=\s*([-.0-9E+]+)", blk)
		if mm:
			sv[key] = _to_float(mm.group(1))

	capture("Ripple height", "ripple_height")
	capture("Ripple length", "ripple_length")
	capture("Mega ripple height", "mega_ripple_height")
	capture("Mega ripple length", "mega_ripple_length")
	capture("Dune height", "dune_height")
	capture("Dune length", "dune_length")
	capture("Sand wave height", "sand_wave_height")
	capture("Sand wave length", "sand_wave_length")
	return sv


def _parse_profiles(text: str) -> Dict[str, List[float]]:
	"""Parse the PROFILES table into arrays: z, concentration, velocity_current, transport_current, velocity_wave, transport_wave."""
	profiles: Dict[str, List[float]] = {
		"z": [],
		"concentration": [],
		"velocity_current": [],
		"transport_current": [],
		"velocity_wave": [],
		"transport_wave": [],
	}

	m = re.search(r"^\s*PROFILES\s*:\s*\n.*?\n(.*)$", text, re.MULTILINE | re.DOTALL)
	if not m:
		return profiles
	# After the header lines, consume rows of six numeric columns
	tail = m.group(1)
	for line in tail.splitlines():
		line = line.strip()
		if not line:
			continue
		cols = re.findall(r"([-.0-9E+]+)", line)
		if len(cols) == 6:
			try:
				z, conc, v_cur, t_cur, v_w, t_w = map(_to_float, cols)
			except ValueError:
				continue
			profiles["z"].append(z)
			profiles["concentration"].append(conc)
			profiles["velocity_current"].append(v_cur)
			profiles["transport_current"].append(t_cur)
			profiles["velocity_wave"].append(v_w)
			profiles["transport_wave"].append(t_w)
		# Stop when a new section begins (defensive)
		elif re.search(r"^[A-Z].*:\s*$", line):
			break

	return profiles


def _parse_fraction_blocks(text: str) -> List[Dict[str, float]]:
	"""Parse per-fraction blocks in multi-fraction output."""
	fracs: List[Dict[str, float]] = []
	# Find all 'FRACTION <n>' occurrences and parse subsequent lines
	for m in re.finditer(r"^\s*FRACTION\s+(\d+)\s+d\(m\)\s*=\s*([-.0-9E+]+)\s*$",
						 text, re.MULTILINE):
		idx = int(m.group(1))
		d_m = _to_float(m.group(2))
		# Find ws for same fraction (search forward from this match)
		start = m.end()
		mm = re.search(rf"^\s*FRACTION\s+{idx}\s+ws\(m/s\)\s*=\s*([-.0-9E+]+)\s*$",
						text[start:], re.MULTILINE)
		ws = _to_float(mm.group(1)) if mm else float('nan')

		# Next, bed/susp/total vectors (search forward from ws or d match)
		tail_start = start + (mm.end() if mm else 0)
		bed = susp = tot = float('nan')
		# Search within a reasonable window (up to next FRACTION or next numbered block)
		window_end = re.search(r"^\s*(FRACTION\s+\d+|1\.\s*BED LOAD TRANSPORT)", text[tail_start:], re.MULTILINE)
		segment = text[tail_start: tail_start + (window_end.start() if window_end else 4000)]
		for line in segment.splitlines():
			if "BED LOAD TRANSPORT VECTOR" in line:
				bed = _to_float(re.search(r"=\s*([-.0-9E+]+)", line).group(1))
			elif "SUSPENDED LOAD TRANSPORT VECTOR" in line:
				susp = _to_float(re.search(r"=\s*([-.0-9E+]+)", line).group(1))
			elif "TOTAL LOAD TRANSPORT VECTOR" in line:
				tot = _to_float(re.search(r"=\s*([-.0-9E+]+)", line).group(1))

		fracs.append({
			"index": idx,
			"d_m": d_m,
			"ws_ms": ws,
			"bed_load_vector": bed,
			"suspended_load_vector": susp,
			"total_load_vector": tot,
		})

	return fracs


def _parse_fraction_transport_arrays(text: str) -> Dict[str, List[float]]:
	"""Collect per-fraction transport values into arrays keyed by descriptor."""
	arrays: Dict[str, List[float]] = {}
	# Iterate fractions in order and collect any named '= value' lines within each fraction segment
	for m in re.finditer(r"^\s*FRACTION\s+(\d+)\s+d\(m\)\s*=\s*([-.0-9E+]+)\s*$",
						 text, re.MULTILINE):
		idx = int(m.group(1))
		start = m.end()
		mm = re.search(rf"^\s*FRACTION\s+{idx}\s+ws\(m/s\)\s*=\s*([-.0-9E+]+)\s*$", text[start:], re.MULTILINE)
		tail_start = start + (mm.end() if mm else 0)
		window_end = re.search(r"^\s*(FRACTION\s+\d+|1\.\s*BED LOAD TRANSPORT)", text[tail_start:], re.MULTILINE)
		segment = text[tail_start: tail_start + (window_end.start() if window_end else 4000)]
		for line in segment.splitlines():
			line = line.strip()
			if not line or "=" not in line:
				continue
			desc, val = _extract_descriptor_and_value(line)
			desc_norm = _normalize_desc(desc)
			arrays.setdefault(desc_norm, []).append(val)
	return arrays


def _parse_fraction_ps(text: str) -> List[float]:
	"""Parse the Fraction PSi values in MF input, if present."""
	m = re.search(r"Diameter DSI.*?\n((?:\s*[-.0-9E+]+\s+[-.0-9E+]+\s*\n)+)", text)
	if not m:
		return []
	block = m.group(1)
	fractions: List[float] = []
	for line in block.strip().splitlines():
		cols = re.findall(r"([-.0-9E+]+)", line)
		if len(cols) >= 2:
			fractions.append(_to_float(cols[1]))
	return fractions


def _parse_fraction_size_arrays(text: str) -> Dict[str, List[float]]:
	"""Collect per-fraction size-related values (d and ws) into arrays."""
	d_arr: List[float] = []
	ws_arr: List[float] = []
	# FRACTION n d(m) and ws(m/s)
	for m in re.finditer(r"^\s*FRACTION\s+(\d+)\s+d\(m\)\s*=\s*([-.0-9E+]+)\s*$", text, re.MULTILINE):
		d_arr.append(_to_float(m.group(2)))
		# Search ws for same fraction after this position
		start = m.end()
		mm = re.search(rf"^\s*FRACTION\s+{m.group(1)}\s+ws\(m/s\)\s*=\s*([-.0-9E+]+)\s*$", text[start:], re.MULTILINE)
		if mm:
			ws_arr.append(_to_float(mm.group(1)))
	out: Dict[str, List[float]] = {}
	if d_arr:
		out["d_m_frac"] = np.array(d_arr)
	if ws_arr:
		out["ws_ms_frac"] = np.array(ws_arr)
	return out


def parse_tr2004_fortran_sf(path: str) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
	"""Parse a single-fraction TR2004 FORTRAN output file.

	Returns:
		single_values: dict of scalar/summary values
		profiles: dict with arrays for z, concentration, velocity_current, transport_current, velocity_wave, transport_wave
	"""
	text = _read_text(path)
	single_values: Dict[str, float] = {}

	# INPUT section
	single_values.update(_parse_input_section(text))

	# PHYSICAL PARAMETERS block
	single_values.update(_parse_physical_parameters(text))

	# Global transport blocks (all fractions)
	single_values.update(_parse_global_transport_blocks(text))

	# Bedforms
	single_values.update(_parse_bedforms(text))

	# Profiles table
	profiles = _parse_profiles(text)

	# Single-fraction CA is not explicitly output by FORTRAN; use lowest concentration profile value
	if "CA" not in single_values and profiles.get("concentration"):
		single_values["CA"] = float(profiles["concentration"][0])


	return single_values, profiles


def parse_tr2004_fortran_mf(path: str) -> Tuple[Dict[str, object], Dict[str, List[float]]]:
	"""Parse a multi-fraction TR2004 FORTRAN output file.

	Returns:
		single_values: dict with scalar values plus structured fraction data under keys:
			- diameters: List[float] (if available from input pairs)
			- fractions_ps: List[float] (if available from input pairs)
			- fractions: List[Dict[str, float]] with per-fraction d_m, ws_ms, bed/suspended/total vectors
		profiles: dict with arrays for z, concentration, velocity_current, transport_current, velocity_wave, transport_wave
	"""
	text = _read_text(path)
	single_values: Dict[str, object] = {}

	# INPUT section
	single_values.update(_parse_input_section(text))

	# Fraction PSi values (from INPUT)
	fracs_ps = _parse_fraction_ps(text)
	if fracs_ps:
		single_values["fractions_ps"] = fracs_ps

	# PHYSICAL PARAMETERS block
	single_values.update(_parse_physical_parameters(text))

# 	# Per-fraction size arrays (optional but useful)
# 	single_values.update(_parse_fraction_size_arrays(text))

	# Per-fraction transport arrays (descriptor-based keys with '_frac' suffix)
	frac_arrays = _parse_fraction_transport_arrays(text)
	for desc_norm, arr in frac_arrays.items():
		# Use normalized mapping when provided; otherwise keep normalized descriptor
		key_base = _NAME_MAP_NORM.get(desc_norm, desc_norm)
		single_values[f"{key_base}_frac"] = np.array(arr)
	
    # Global transport blocks (all fractions)
	single_values.update(_parse_global_transport_blocks(text))

	# Bedforms
	single_values.update(_parse_bedforms(text))

	# Profiles table
	profiles = _parse_profiles(text)

	return single_values, profiles


if __name__ == "__main__":
	# Minimal demo: parse the provided sample files and print a brief summary
	import sys
	paths = sys.argv[1:]
	if not paths:
		print("Usage: python parseTR2004_fortran_new.py <path_to_OUT> [<path_to_OUT> ...]")
		sys.exit(0)
	for p in paths:
		txt = _read_text(p)
		ns_m = re.search(r"^\s*NS\s*=.*?\n\s*(\d+)", txt, re.MULTILINE)
		ns = int(ns_m.group(1)) if ns_m else 1
		if ns == 1:
			sv, prof = parse_tr2004_fortran_sf(p)
		else:
			sv, prof = parse_tr2004_fortran_mf(p)
		print(f"Parsed: {p}")
		print(f"  single_values keys: {len(sv)}")
		print(f"  profiles rows: {len(prof.get('z', []))}")



def map_for_to_py(for_sv, for_prof):
	"""Map FORTRAN-parsed dicts (for_prof, for_sv) to Python model key names.

	Returns two dicts: (py_sv, py_prof) containing only mapped keys that exist in the inputs.
	Handles MF-specific `_frac` arrays: included only when NS > 1.
	"""

	# mapping dict, with key-key pairs. The first key is the FOR key, the second is the .py keyname it should be renamed to
	mapping_prof = {
		'z': 'z',
		'concentration': 'csand',
		'velocity_current': 'UCz',
		'transport_current': None,  # not directly available in cartesian reference frame of TR2004.py
		'velocity_wave': 'UWz',
		'transport_wave': None,     # ditto - though transformation is possible via angles recorded
	}

	# Anything not computed inside either model is left out.
	# The .OUT file contains only the fraction-specific value of the LAST fraction in MF mode
	# for many output parameters (intermediate values like mixing, bottom stress, etc).
	# Therefore these will not line up compared to the python output, except for the very last fraction.
	mapping_sv = {
		'TR': 'Tp1',
		'PHI': 'phi',
		'L': 'L',
		'DSUS': 'Dsus',
		'UBW': 'Ubw',
		'UBWF': 'Ubwfor',
		'UBWB': 'Ubwback',
        'UBWr': 'UBWr',
		'ABW': 'Abw',
		'DELW': 'DELw',
		'DELM': 'DELm',
		'DS': 'DS',
		'EBW': 'EBW',
		'EMAXW': 'EMAXW',
		'EMAXC': 'EMAXC',
		'BETAW': 'betaw',
		'TAUW': 'tauw',
		'TAUC': 'tauc',
		'TAUWEF': 'tauw_eff',
		'TAUCEF': 'tauc_eff',
		'TAUCWE': 'taucw_eff',
		'FW': 'fw',
		'FW1': 'fw1',
		'FC': 'fc',
		'FC1': 'fc1',
		'PROFACT': 'profact',
		'MUC': 'mu_c',
		'MUW': 'mu_w',
		'RC': 'RC',
		'RW': 'RW',
		'RA': 'RA',
        'WS': 'wsi',
		'WSB': 'wsbed',
		'RMOB': 'RMob',
        
          # Single-fraction only
          'TAUCR': 'taucr',
          'Tcw': 'Tcw',
          'DSUS': 'Dsus',
          'CA': 'CA',
          'Qs': 'qsus_tot_dint',
		'Qs_Cdir': 'qs_dint',  # Fortran Qs already includes asymmetry in total vector magnitude, so these are not actually the same
		'Qb': 'qb',
		'Qtot': 'qtot',
        
		# Multi-fraction arrays
		'Qb_frac': 'qb_frac',
		'Qs_frac': 'qsus_tot_dint_frac',
		'Qtot_frac': 'qtot_frac',
		'Qsasym_Wdir': 'qs_asym',      # wave asym transport always in wave direction
		'Qsasym_Wdir_frac': 'qs_asym_frac',
	}

	py_format_prof: Dict[str, np.ndarray] = {}
	py_format_sv: Dict[str, object] = {}

	# Profiles mapping (only keep those with a non-None target and present in input)
	for src, dst in mapping_prof.items():
		if dst is None:
			continue
		if src in for_prof:
			py_format_prof[dst] = np.array(for_prof[src])

	# Single values mapping
	ns = int(for_sv.get('NS', 1) or 1)
	for src, dst in mapping_sv.items():
		# Skip MF-only arrays in SF mode
		if ns == 1 and src.endswith('_frac'):
			continue
		if dst is None:
			continue
		if src in for_sv:
			py_format_sv[dst] = for_sv[src]

	return py_format_sv, py_format_prof

