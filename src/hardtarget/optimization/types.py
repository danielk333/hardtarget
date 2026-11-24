"""General Matched Filter Optimization type specifics"""

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from hardtarget.types import CfgParams, OutputBase, ProParams


@dataclass(frozen=True)
class OptimizeCfgParams(CfgParams):
    """
    Optimize specific configuration parameters,
    can be configured under the optmize section in the .ini file.

    Args:
        path: path to analysis to optimize
    """

    path: str = "unkwn"


@dataclass(frozen=True)
class OptimizeProParams(ProParams):
    """
    Optimize specific process parameters

    Args:
        acceleration_step: Acceleration step
    """

    acceleration_step: int = 2
    il0_rx_window_indices: npt.NDArray[np.int32] = field(default_factory=lambda: np.empty(2, dtype=np.int32))


class MFOptimizeVariables(NamedTuple):
    """Container for compacting the variables set by the GMF Optimize function."""

    ranges_opt: npt.NDArray[np.float64]
    range_rates_opt: npt.NDArray[np.float64]
    range_accelerations_opt: npt.NDArray[np.float64]
    mf_opt_response: npt.NDArray[np.float64]  # peak magnitude
    noise_power: npt.NDArray[np.float32]
    t: npt.NDArray[np.float32]


@dataclass(frozen=True)
class MFOptimizeOutArgs(OutputBase):
    ranges_opt: npt.NDArray[np.float64]
    range_rates_opt: npt.NDArray[np.float64]
    range_accelerations_opt: npt.NDArray[np.float64]
    mf_opt_response: npt.NDArray[np.float64]
    noise_power: npt.NDArray[np.float32]


class OptStart(NamedTuple):
    ranges: float = 0.0
    range_rates: float = 0.0
    range_accelerations: float = 0.0
    noise_power: float = 0.0
    t: float = 0.0
