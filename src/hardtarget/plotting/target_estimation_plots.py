"""Plotting tools for analysed output"""

import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.lines import Line2D
from scipy import constants

from hardtarget.target_estimation.types import (
    ExtendedTargetEstimationProParams,
    MFOutArgs,
    TargetEstimationCfgParams,
)
from hardtarget.types import ExpDef

from .utils import _convert


def plot_peaks(
    axes: npt.NDArray,  # of type Axes
    out_data: MFOutArgs,
    exp: ExpDef,
    cfg: TargetEstimationCfgParams,
    pro: ExtendedTargetEstimationProParams,
    monostatic: bool = True,
    snr_dB_limit: float | None = None,
) -> tuple[npt.NDArray, None]:  # of type Axes
    """
    Plot peaks

    Args:
        axes: Matplotlib axes matrix for subplotting
        out_data: Matched filter output data
        exp: Experiment parameters
        cfg: Configuration parameters
        pro: Process parameters
        monostatic (optional): Receiver and tranceiver located at the same location.
        snr_dB_limit (optional): Signal to noise decibel limit, if set data points above limit will be highlighted.

    Returns:
        Updated axes
    """

    r_inds = np.argmax(out_data.snr_grid, axis=1)
    coh_inds = np.arange(out_data.mf_response_grid.shape[0])

    min_acc = cfg.min_acceleration
    max_acc = cfg.max_acceleration

    snr = out_data.snr_grid
    snr = snr[coh_inds, r_inds]
    snrdb = 10 * np.log10(snr)

    if snr_dB_limit:
        inds = snrdb > snr_dB_limit
    else:
        inds = np.zeros(out_data.t.shape, dtype=np.bool)
    not_inds = np.logical_not(inds)

    _inds_sty = dict(marker=".", ls="none", color="r")
    _not_inds_sty = dict(marker=".", ls="none", color="b")

    t = out_data.t
    r = _convert(out_data.ranges, monostatic=monostatic)
    v = _convert(out_data.range_rates, monostatic=monostatic)
    a = _convert(out_data.range_accelerations, monostatic=monostatic, km=False)

    axes[0, 0].plot(t[inds], r[inds], **_inds_sty)
    axes[0, 0].plot(t[not_inds], r[not_inds], **_not_inds_sty)
    axes[0, 0].set_xlabel("Time [s]")
    axes[0, 0].set_ylabel("range [km]")

    axes[0, 1].plot(t[inds], v[inds], **_inds_sty)
    axes[0, 1].plot(t[not_inds], v[not_inds], **_not_inds_sty)
    axes[0, 1].set_xlabel("Time [s]")
    axes[0, 1].set_ylabel("range rate [km/s]")

    axes[1, 0].plot(t[inds], a[inds], **_inds_sty)
    axes[1, 0].plot(t[not_inds], a[not_inds], **_not_inds_sty)
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("acceleration [m/s/s]")
    if min_acc != max_acc:
        axes[1, 0].set_ylim([min_acc, max_acc])

    axes[1, 1].plot(t[inds], np.sqrt(snr[inds]), **_inds_sty)
    axes[1, 1].plot(t[not_inds], np.sqrt(snr[not_inds]), **_not_inds_sty)
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_ylabel("sqrt(SNR)")

    return axes, None


def plot_detections(
    axes: npt.NDArray,  # of type axes
    out_data: MFOutArgs,
    exp: ExpDef,
    cfg: TargetEstimationCfgParams,
    pro: ExtendedTargetEstimationProParams,
    monostatic: bool = True,
    snr_dB_limit: float = 15.0,
) -> tuple[npt.NDArray, list[list[Line2D]]]:  # of type Axes
    """
    Plot detections

    Args:
        axes: Matplotlib axes matrix for subplotting
        out_data: Matched filter output data
        exp: Experiment parameters
        cfg: Configuration parameters
        pro: Process parameters
        monostatic (optional): Receiver and tranceiver located at the same location.
        snr_dB_limit (optional): Signal to noise decibel limit, filter out indexes that does not meet the
                                 limit.

    Returns:
        Updated axes and handles of the axis
    """

    r_inds = np.argmax(out_data.snr_grid, axis=1)
    coh_inds = np.arange(out_data.mf_response_grid.shape[0])

    min_acc = cfg.min_acceleration
    max_acc = cfg.max_acceleration

    # TODO: Old way, take out the noise power grid per range instead
    nf_vec = np.nanmedian(out_data.noise_power_grid, axis=0)
    nf_vec = nf_vec.reshape((1, nf_vec.size))

    snr = out_data.snr_grid
    snr = snr[coh_inds, r_inds]
    snrdb = 10 * np.log10(snr)

    inds = snrdb > snr_dB_limit

    _style = dict(ls="none", marker=".")

    h00 = axes[0, 0].plot(out_data.t[inds], _convert(out_data.ranges[inds], monostatic=monostatic), **_style)
    axes[0, 0].set_xlabel("Time [s]")
    axes[0, 0].set_ylabel("range [km]")

    h01 = axes[0, 1].plot(
        out_data.t[inds], _convert(out_data.range_rates[inds], monostatic=monostatic), **_style
    )
    axes[0, 1].set_xlabel("Time [s]")
    axes[0, 1].set_ylabel("range rate [km/s]")

    h10 = axes[1, 0].plot(
        out_data.t[inds],
        _convert(out_data.range_accelerations[inds], km=False, monostatic=monostatic),
        **_style,
    )
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("acceleration [m/s/s]")
    if min_acc != max_acc:
        axes[1, 0].set_ylim([min_acc, max_acc])

    h11 = axes[1, 1].plot(out_data.t[inds], snrdb[inds], **_style)
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_ylabel("SNR [dB]")

    range_data = _convert(out_data.ranges)
    range_rate_data = _convert(out_data.range_rates)
    acceleration_data = _convert(out_data.range_accelerations, km=False)

    h11 = axes[0, 2].plot(range_data, range_rate_data, **_style)
    axes[0, 2].set_xlabel("range [km]")
    axes[0, 2].set_ylabel("range rate [km/s]")

    h11 = axes[1, 2].plot(range_data, acceleration_data, **_style)
    axes[1, 2].set_xlabel("range [km]")
    axes[1, 2].set_ylabel("acceleration [km/s/s]")
    if min_acc != max_acc:
        axes[1, 2].set_ylim([min_acc, max_acc])

    handles = [[h00, h01], [h10, h11]]
    return axes, handles


def plot_map(
    axes: list[Axes],
    out_data: MFOutArgs,
    exp: ExpDef,
    cfg: TargetEstimationCfgParams,
    pro: ExtendedTargetEstimationProParams,
) -> tuple[list[Axes], list[QuadMesh | list[Line2D]]]:
    """
    Plot map

    Args:
        axes: Matplotlib axes matrix for subplotting
        out_data: Matched filter output data
        exp: Experiment parameters
        cfg: Configuration parameters
        pro: Process parameters

    Returns:
        Updated axes and handles of the axis
    """

    # GMF
    gmf_data_dB = 10 * np.log10(np.abs(out_data.mf_response_grid.T))

    _, coh_int_num = gmf_data_dB.shape
    coh_ints = np.arange(0, coh_int_num)
    range_gates = pro.ranges * exp.sample_rate / constants.c
    X, Y = np.meshgrid(coh_ints, range_gates)
    h00 = axes[0].pcolormesh(X, Y, gmf_data_dB)
    axes[0].set_xlabel("Integration number")
    axes[0].set_ylabel("Range gates")
    axes[0].set_title("GMF decoded power [dB]")

    # Noise data
    nf_data_dB = 10 * np.log10(out_data.noise_power_grid.T)
    h01 = axes[1].pcolormesh(X, Y, nf_data_dB)
    axes[1].set_xlabel("Integration number")
    axes[1].set_ylabel("Range gates")
    axes[1].set_title("Estimated noise power [dB]")

    # Noise floor, TODO: This is not correct anymore with the new solution,?
    nf_vec = np.nanmedian(out_data.noise_power_grid, axis=0)
    nf_vec = nf_vec.reshape((1, nf_vec.size))
    nf_range = np.nanmedian(nf_vec, axis=0)

    h10 = axes[2].plot(range_gates, nf_range)
    axes[2].set_xlabel("Ranges [km]")
    axes[2].set_ylabel("Median noise power [arb. unit]")
    axes[2].set_title("Range dependant noise floor")

    handles = [h00, h01, h10]
    return axes, handles  # type: ignore[return-value]
