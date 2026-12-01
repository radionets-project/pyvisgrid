from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["get_fits_data_idx", "get_ms_data_idx"]

STOKES_PARAMETER_FORMULAS = {
    "I": {
        "linear": "XX+YY",
        "circular": "RR+LL",
    },
    "V": {
        "linear": "i(YX-XY)",
        "circular": "RR-LL",
    },
    "Q": {
        "linear": "XX-YY",
        "circular": "RL-LR",
    },
    "U": {
        "linear": "XY+YX",
        "circular": "i(LR-RL)",
    },
}

# From http://github.com/casacore/casacore/blob/master/measures/Measures/Stokes.h
MS_CORR_TYPES = [
    "Undefined",
    # standard stokes parameters
    "I",
    "Q",
    "U",
    "V",
    # circular correlation products
    "RR",
    "RL",
    "LR",
    "LL",
    # linear correlation products
    "XX",
    "XY",
    "YX",
    "YY",
    # mixed correlation products
    "RX",
    "RY",
    "LX",
    "LY",
    "XR",
    "XL",
    "YR",
    "YL",
    # general quasi-orthogonal correlation products
    "PP",
    "PQ",
    "QP",
    "QQ",
]

MS_CORR_TYPES = dict(zip(MS_CORR_TYPES, np.arange(len(MS_CORR_TYPES)).tolist()))

FITS_CORR_TYPES = {
    "I": 1,
    "Q": 2,
    "U": 3,
    "V": 4,
    "RR": -1,
    "LL": -2,
    "RL": -3,
    "LR": -4,
    "XX": -5,
    "YY": -6,
    "XY": -7,
    "YX": -8,
}


@dataclass
class Correlation:
    name: str
    corr_types: ArrayLike

    def get_corr_idx(self) -> int:
        raise NotImplementedError()

    def is_in_types(self) -> bool:
        return self.get_corr_idx() in self.corr_types

    def get_data_idx(self) -> int:
        return int(np.argwhere(self.corr_types == self.get_corr_idx()).ravel()[0])


class MSCorrelation(Correlation):
    def get_corr_idx(self) -> int:
        return MS_CORR_TYPES[self.name]


class FITSCorrelation(Correlation):
    def get_corr_idx(self) -> int:
        return FITS_CORR_TYPES[self.name]


def _decode_stokes_formula(formula: str, corr_types: ArrayLike, file_type: str):
    imaginary = formula.startswith("i")
    signum = -1 if "-" in formula else 1
    correlations = (
        formula.replace("i", "")
        .replace("(", "")
        .replace(")", "")
        .split("-" if signum == -1 else "+")
    )

    match file_type.lower():
        case "ms":
            correlation_obj = [
                MSCorrelation(name=name, corr_types=corr_types) for name in correlations
            ]
        case "fits":
            correlation_obj = [
                FITSCorrelation(name=name, corr_types=corr_types)
                for name in correlations
            ]
        case _:
            raise ValueError("Valid file types are 'FITS' or 'MS'!")

    return {
        "imaginary": imaginary,
        "signum": signum,
        "correlations": correlation_obj,
    }


def _get_data_idx(stokes_comp: str, corr_types: ArrayLike, file_type: str) -> dict:
    output = {
        "imaginary": False,
        "signum": 1,
        "data_idx": [None, None],
    }

    for mode in ["circular", "linear"]:
        calc_params = _decode_stokes_formula(
            STOKES_PARAMETER_FORMULAS[stokes_comp][mode],
            corr_types=corr_types,
            file_type=file_type,
        )
        valid = [
            correlation.is_in_types() for correlation in calc_params["correlations"]
        ]

        if not np.all(valid):
            continue

        output["imaginary"] = calc_params["imaginary"]
        output["signum"] = calc_params["signum"]
        output["data_idx"] = [
            correlation.get_data_idx() for correlation in calc_params["correlations"]
        ]

    if output["data_idx"] == [None, None]:
        raise IndexError(
            "The Measurement Set does not contain valid correlations to "
            f"calculate Stokes {stokes_comp}."
        )

    return output


def get_fits_data_idx(stokes_comp: str, crval3: int, cdelt3: int, naxis3: int) -> dict:
    return _get_data_idx(
        stokes_comp=stokes_comp,
        corr_types=np.arange(
            start=crval3, stop=crval3 + cdelt3 * naxis3, step=cdelt3, dtype=int
        ),
        file_type="FITS",
    )


def get_ms_data_idx(stokes_comp: str, corr_types: ArrayLike) -> dict:
    return _get_data_idx(stokes_comp=stokes_comp, corr_types=corr_types, file_type="MS")
