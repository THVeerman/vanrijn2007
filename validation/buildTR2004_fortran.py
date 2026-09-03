# -*- coding: utf-8 -*-
"""
Created on Thu Sep 25 11:23:42 2025

@author: Thomas Veerman
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable, List, Sequence, Tuple, Dict, Any, Literal, Optional
import re
import pathlib

# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class SingleFractionInput:
	HD: float
	VR: float
	UR: float
	HS: float
	TP: float
	PHI: float
	D10: float
	D50: float
	D90: float
	PCLAY: float = 0.0
	RTYPE: int = 3
	FCR: float = 1.0
	TE: float = 15.0
	SA: float = 30.0


@dataclass
class MultiFractionInput:
	HD: float
	VR: float
	UR: float
	HS: float
	TP: float
	PHI: float
	DSI: Sequence[float]
	PSI: Sequence[float]
	PCLAY: float = 0.0
	RTYPE: int = 3
	FCR: float = 1.0
	TE: float = 15.0
	SA: float = 30.0

	def __post_init__(self):
		if len(self.DSI) != len(self.PSI):
			raise ValueError("DSI and PSI must have equal length")
		if not (0.999 <= sum(self.PSI) + self.PCLAY <= 1.001):
			# allow small floating point tolerance
			raise ValueError("Sum(PSI)+PCLAY must be 1.0 (within tolerance)")


# ---------------------------------------------------------------------------
# INPUT BUILDERS
# ---------------------------------------------------------------------------

INPUT_HEADER_SINGLE = (
	"{HD:.2f}        HD   = WATER DEPTH [ M ]\n"
	"{VR:.2f}        VR   = MEAN VEL. IN CURRENT DIR. [ M/S ]\n"
	"{UR:.2f}        UR   = MEAN VEL. IN WAVE DIR(-BACK) [ M/S ]\n"
	"{HS:.2f}        HS   = SIGNIFICANT WAVE HEIGHT [ M ]\n"
	"{TP:.2f}        TP   = PEAK WAVE PERIOD [ S ]\n"
	"{PHI:.2f}       PHI  = ANGLE CURRENT AND WAVES 0-360 [ DEG ]\n"
)

INPUT_FOOTER = (
	"{PCLAY:.2f}        PCLAY = FRACTION OF CLAY (0-8 mu)IN BED\n"
	"{RTYPE}           TYPE OF  ROUGHNESS (RIVER=1; ESTUARY=2; SEA=3)\n"
	"{FCR:.1f}         FCR= CORR.FACTOR CRIT. BED SH. ST.[default=1]\n"
	"{TE:.1f}        TE   = WATER TEMPERATURE [ CELSIUS ]\n"
	"{SA:.1f}         SA   = SALINITY OF FLUID [ PROMILLE ]\n"
)


def build_input_single(params: SingleFractionInput) -> str:
	"""Build contents of TR2004 input file for a single-fraction run.

	Returns the text (does not write). Use write=path via wrapper to persist.
	"""
	body = INPUT_HEADER_SINGLE.format(**asdict(params))
	# For single fraction the Fortran expects NS=1 then three lines D10 D50 D90
	body += "1           NS= NUMBER OF SAND FRACTIONS\n"
	body += f"{params.D10:0.6f}    Diameter DSI [M],Fraction PSi;SUM PSi+PCLAY=1\n"
	body += f"{params.D50:0.6f}    Diameter DSI [M],Fraction PSi;SUM PSi+PCLAY=1\n"
	body += f"{params.D90:0.6f}    Diameter DSI [M],Fraction PSi;SUM PSi+PCLAY=1\n"
	body += INPUT_FOOTER.format(**asdict(params))
	return body


def build_input_multi(params: MultiFractionInput) -> str:
	"""Build contents of TR2004 input file for a multi-fraction run.

	Format mirrors the provided multi-fraction example, each DSI/PSI pair on a line.
	"""
	body = INPUT_HEADER_SINGLE.format(**asdict(params))
	NS = len(params.DSI)
	body += f"{NS}           NS= NUMBER OF SAND FRACTIONS\n"
	for d, p in zip(params.DSI, params.PSI):
		body += f"{d:0.6g}, {p:g}\n"
	body += INPUT_FOOTER.format(**asdict(params))
	return body


def build_tr2004_input(mode: Literal['single','multi'], **kwargs) -> str:
	"""Wrapper to build input file text.

	Parameters
	----------
	mode : 'single' | 'multi'
		Select builder.
	kwargs :
		Passed to dataclass constructor.
	"""
	if mode == 'single':
		params = SingleFractionInput(**kwargs)  # type: ignore[arg-type]
		return build_input_single(params)
	elif mode == 'multi':
		params = MultiFractionInput(**kwargs)  # type: ignore[arg-type]
		return build_input_multi(params)
	else:
		raise ValueError("mode must be 'single' or 'multi'")


