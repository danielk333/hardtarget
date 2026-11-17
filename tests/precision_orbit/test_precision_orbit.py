"""
This test is verifying the hardtarget functionality by comparing a precision orbit satellite (SENTINEL-2B)
position and hardtargets range and velocity estimation from the eiscat uhf (Tromso) measurement of the object.

The object is noticed in the EISCAT_leo_mpark_2.1u_EI@uhf_20240704_100019_278878.hdf5 at 24-07-04T10:21:16
"""

import argparse
import datetime as dt
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pytest
import radardef
import scipy.constants
from mpl_toolkits.mplot3d import Axes3D
from pyant.plotting import gain_heatmap
from radardef.tools.mpi_tools import CommBar, get_mpi
from radardef.types import BeamType, EiscatUHFLocation
from scipy import constants
from spacecoords import frames, interpolation, linalg, spherical

from hardtarget import load_analysed_data, target_estimation
from hardtarget.analyse import echo_search
from hardtarget.constants import TargetEstimationMethod
from hardtarget.echo_search.types import EchoSearchCfgParams, EchoSearchOutArgs, EchoSearchProParams
from hardtarget.plotting.echo_search_plot import plot_echo_search
from hardtarget.process.utils import sample_interval_to_closest_ipp
from hardtarget.target_estimation.dpt.dpt_process import DPTProcess
from hardtarget.target_estimation.dpt.types import DPTCfgParams
from hardtarget.target_estimation.gmf.gmf_process import GMFProcess
from hardtarget.target_estimation.gmf.types import GMFCfgParams
from hardtarget.target_estimation.trajectory_fitting import fit_trajectory
from hardtarget.target_estimation.types import MFOutArgs
from hardtarget.types import Bounds, CfgParams, ExpDef, ProParams
from hardtarget.utils.time_conversion import time_interval_to_sample_bound
from tests.precision_orbit.utils import cdse
from tests.precision_orbit.utils.dt_standard import str_to_dt


# Sky temp specifics
def missing_dependency(name):
    def _fail(*args, **kwargs):
        raise ImportError(f"'{name}' is required for this feature, but it is not installed.")

    return _fail


try:
    from astropy.time import Time, TimeDelta
    from pygdsm import GlobalSkyModel16
    from radardef.tools import sky_temperature
except ImportError:
    Time = TimeDelta = missing_dependency("astropy")
    GlobalSkyModel16 = missing_dependency("pygdsm")
    sky_temperature = missing_dependency("pygdsm/astropy")


gmf_cfg = GMFCfgParams(
    n_ipp=1,
    ipp_offset=0,
    samp_offset=3,
    min_range_gate=5500,
    max_range_gate=6000,
    min_acceleration=0,
    max_acceleration=0,
    range_gate_step=1,
    range_gate_sub_resolution=15,
    frequency_decimation=1,
    num_cohints_per_file=2,
    node_gpus=1,
    acceleration_steps=1,
    refine_doppler=True,
    refine_acceleration=False,
)

dpt_cfg = DPTCfgParams(
    n_ipp=2,
    ipp_offset=0,
    samp_offset=3,
    min_range_gate=4000,
    max_range_gate=8000,
    min_acceleration=0,
    max_acceleration=0,
    range_gate_step=1,
    frequency_decimation=1,
    num_cohints_per_file=10,
    node_gpus=1,
    ipp_delay_parameter=1,
)

echo_search_cfg = EchoSearchCfgParams(
    n_ipp=1,
    ipp_offset=0,
    samp_offset=3,
    min_range_gate=4000,
    max_range_gate=8000,
    range_gate_step=1,
    num_cohints_per_file=10,
    node_gpus=1,
    doppler_freq_min=4100,
    doppler_freq_max=6600,
    doppler_freq_step=5,
)


# Verify precision orbit estimation for different methods
@pytest.mark.parametrize(
    "params", [(TargetEstimationMethod.fgmf, gmf_cfg), (TargetEstimationMethod.fdpt, dpt_cfg)]
)
def test_verify_analysis_orbit_data(
    plot,
    data_params,
    params: tuple[TargetEstimationMethod, CfgParams],
    snrdb_limit: float,
    include_xcorr=False,
    true_snr=False,
    sky_temp=False,
    progress=False,
):

    SAT, COPERNICUS_USR, COPERNICUS_PWD, MEASUREMENT, ORBIT, IMPL = data_params

    method_lib, cfg = params

    # Temp or given dir to store precision orbit data
    tmp_dir = tempfile.TemporaryDirectory()
    orb_dir = Path(ORBIT) if ORBIT else Path(tmp_dir.name)
    # relies on knowing filename from `cdse.download_orbit_data`
    orb_file = orb_dir / "data.eof"

    # Time object is noticed in eiscat data
    if SAT == "2B":
        start_time = str_to_dt("2024-07-04T10:21:13.350")
        end_time = str_to_dt("2024-07-04T10:21:21.000")
    else:
        start_time = str_to_dt("2024-12-09T15:29:57.000")
        end_time = str_to_dt("2024-12-09T15:30:08.000")
        cfg = cfg.copy(min_range_gate=10000, max_range_gate=12000, samp_offset=0)

    # get precision orbit data to interpolate
    data_id = cdse.get_orbit_data_id(SAT, start_time, end_time)
    if not orb_file.exists():
        access_token = cdse.generate_token(COPERNICUS_USR, COPERNICUS_PWD)
        cdse.download_orbit_data(
            data_id=data_id,
            access_token=access_token,
            output_dir=orb_dir,
        )

    orbit_data = cdse.extract_eof_data_block(
        orb_file, start_time - dt.timedelta(hours=1), end_time + dt.timedelta(hours=1)
    )
    t, pos = zip(*orbit_data)

    t = np.array(
        [str_to_dt(x).timestamp() for x in t],
        dtype=np.float64,
    )

    # Interpolate satellite position to get the full orbit
    pos = np.asarray(pos, dtype=np.float64).T
    interpolated_satellite_pos = interpolation.Legendre8(states=pos, t=t)

    # Measurement source station
    radar_station = radardef.EiscatUHF(
        location=EiscatUHFLocation.TROMSO,
        beam_type=BeamType.CASSEGRAIN,
    )
    reader = radar_station.load_data(MEASUREMENT)
    assert reader is not None
    exp_def = reader.exp_def

    # Analyse data
    comm = get_mpi()
    target_estimation_dir = Path(tmp_dir.name) / "target_estimation"
    result = target_estimation(
        data=reader,
        config=cfg,
        output=target_estimation_dir,
        start_time=start_time,
        end_time=end_time,
        relative_time=False,
        progress=progress,
        method_lib=method_lib,
        implementation=IMPL,
        comm=comm,
        exp_def=exp_def,
    )

    comm.barrier()

    if include_xcorr:
        echo_search_dir = Path(tmp_dir.name) / "echo_search"
        echo_results = echo_search(
            data=reader,
            config=echo_search_cfg,
            output=echo_search_dir,
            start_time=start_time,
            end_time=end_time,
            relative_time=False,
            progress=progress,
            implementation=IMPL,
            comm=comm,
            exp_def=exp_def,
        )

    if comm.rank != 0:
        return

    assert result["dir"] is not None

    # Load results
    load_ret: tuple[MFOutArgs, ExpDef, GMFCfgParams, ProParams] = load_analysed_data(target_estimation_dir)
    out, exp, cfg, pro = load_ret

    if include_xcorr:
        echo_ret: tuple[EchoSearchOutArgs, ExpDef, EchoSearchCfgParams, EchoSearchProParams] = (
            load_analysed_data(echo_search_dir)
        )
        echo, _, _, _ = echo_ret

    # The parameter reference is always at the integration start
    t_analysed = out.epoch_us * 1e-6 + out.t

    # First estimate the outward light time from the position at transmission.
    orbit_at_transmission = interpolated_satellite_pos.get_state(t_analysed)
    approximate_one_way_range_m = np.linalg.norm(
        orbit_at_transmission[:3, :] - radar_station.ecef[:, None], axis=0
    )

    # Evaluate the orbit at the corresponding scattering time, while keeping
    # the measurement timestamps at the integration start (monostatic geometry).
    # I.e. we estimate the parameters for a transmitted reference time t0 but this corresponds to
    # the parameters of the object at scattering time t0 + LT
    scattering_times = t_analysed + approximate_one_way_range_m / scipy.constants.c
    satellite_orbit = interpolated_satellite_pos.get_state(scattering_times)
    satellite_enu = radar_station.enu(satellite_orbit)
    r_rel, v_rel = generate_measurements(
        satellite_orbit,
        satellite_enu,
        satellite_enu,
    )

    uw_p_rel = (2 * np.pi * r_rel) / exp.wavelength

    # Extract indexes where an object is present
    snrdb = 10 * np.log10(out.snr)
    inds = snrdb > snrdb_limit

    # Calculate delta range (real vs estimated)
    dr = r_rel[inds] - out.ranges[inds]
    dr_limit = 100

    # Calculate delta velocity (real vs estimated)
    dv = v_rel[inds] - out.range_rates[inds]
    dv_limit = 5

    # Calculate delta phase (real vs estimated)
    # uw_p_rel = p_rel
    uw_p_est = out.phases
    aligned_p_rel = uw_p_rel - uw_p_rel[0]
    aligned_p_est = uw_p_est - uw_p_est[0]
    dp = np.abs(aligned_p_rel[inds] - aligned_p_est[inds])

    # Calculate true SNR from the known range and range_rate
    if true_snr:
        if isinstance(cfg, GMFCfgParams):
            process = GMFProcess(config=cfg, data=reader)
        elif isinstance(cfg, DPTCfgParams):
            process = DPTProcess(config=cfg, data=reader)
        else:
            return
        # bounds
        t_start_usec, t_end_usec = reader.epoch_bounds
        epoch_usec = Bounds(int(t_start_usec), int(t_end_usec))

        sample_bounds = time_interval_to_sample_bound(
            start_time=start_time,
            end_time=end_time,
            time_bounds=(epoch_usec.start * 1e-6, epoch_usec.end * 1e-6),
            sample_rate=exp_def.sample_rate,
            relative_time=False,
        )

        sample_bounds = sample_interval_to_closest_ipp(
            sample_bounds=sample_bounds, ipp_samps=exp_def.ipp_samps
        )

        sample_bounds = Bounds(sample_bounds.start + cfg.samp_offset, sample_bounds.end + cfg.samp_offset)

        n_cohints = int((sample_bounds.end - sample_bounds.start) // (exp_def.ipp_samps * cfg.n_ipp))

        if progress:
            snr_prog = CommBar(tot=n_cohints, desc="True SNR estimation", multi_process_bar=False)
        else:
            snr_prog = None

        expected_snr_db = np.zeros((n_cohints,))
        for cohint in range(n_cohints):
            tx, rx, ipp = process.get_data(
                start_sample=sample_bounds.start + cohint * exp_def.ipp_samps * cfg.n_ipp,
                read_length=exp_def.ipp_samps * cfg.n_ipp,
                sub_resolution=cfg.range_gate_sub_resolution,
            )

            true_gate = r_rel[cohint] / constants.c * exp_def.sample_rate
            true_range_index = int(true_gate) - cfg.min_range_gate - 1
            true_template_index = int(
                (true_gate - cfg.min_range_gate - 1 - true_range_index) * cfg.range_gate_sub_resolution
            )
            true_offset = true_template_index / cfg.range_gate_sub_resolution
            sub_res_steps = np.linspace(0, 1, cfg.range_gate_sub_resolution, endpoint=False)
            best_sub_res_ind = min(
                range(len(sub_res_steps)), key=lambda i: abs(sub_res_steps[i] - true_offset)
            )
            best_tx = tx[:, best_sub_res_ind]
            true_doppler = v_rel[cohint] * exp_def.radar_frequency * 1e6 / constants.c
            shifted_model = np.conj(best_tx) * np.exp(
                -1j
                * 2
                * constants.pi
                * true_doppler
                * np.arange(1, len(best_tx) + 1)
                * exp_def.t_samp_usec
                * 1e-6
            )

            decoded = shifted_model * rx[true_range_index : true_range_index + best_tx.size]
            signal_power = np.abs(np.mean(decoded)) ** 2

            noise_power_per_sample = np.var(decoded)
            snr_per_sample = signal_power / noise_power_per_sample
            snr_integrated = snr_per_sample * decoded.size
            expected_snr_db[cohint] = 10.0 * np.log10(snr_integrated)

            if snr_prog:
                snr_prog.update(1)
        if snr_prog:
            snr_prog.close()

    else:
        expected_snr_db = None

    if plot:
        # --- Plot estimation vs real range/velocity ---
        fig, ax = plt.subplots(3, 2)
        fig.suptitle(
            f"High precision analysis using {'Simulated' if cfg.tx_signal_model else 'Measured'} TX signal"
        )
        # Real vs estimated range
        ax[0, 0].plot(t_analysed, (r_rel * 0.5) / 1000, marker=".", color="g", label="Real range")
        ax[0, 0].plot(
            t_analysed[inds],
            (out.ranges[inds] * 0.5) / 1000,
            marker=".",
            ls="none",
            color="r",
            label="Estimated range",
        )
        ax[0, 0].set_xlabel("Time [s]")
        ax[0, 0].set_ylabel("range [km]")
        ax[0, 0].set_title("Real vs Estimated Range")
        ax[0, 0].legend()

        # Range delta
        ax[0, 1].plot(t_analysed[inds], dr, marker=".", ls="none", label=r"$\Delta r$")
        ax[0, 1].axhline(np.mean(dr), linestyle="--", color="g", label=r"$\bar{\Delta r}$")
        ax[0, 1].axhline(dr_limit, linestyle="--", color="r", label="limit")
        ax[0, 1].axhline(-dr_limit, linestyle="--", color="r")
        ax[0, 1].set_xlabel("Time [s]")
        ax[0, 1].set_ylabel("Delta range [m]")
        ax[0, 1].set_title("Delta range")
        ax[0, 1].legend()

        # Real vs estimated velocity
        ax[1, 0].plot(t_analysed[inds], v_rel[inds], marker=".", color="g", label="Real vel")
        ax[1, 0].plot(
            t_analysed[inds], out.range_rates[inds], marker=".", color="r", ls="none", label="Estimated vel"
        )
        if include_xcorr:
            ax[1, 0].plot(
                t_analysed[inds],
                ((echo.best_doppler / (exp.radar_frequency * 1e6)) * scipy.constants.c)[inds],
                marker=".",
                color="orange",
                ls="none",
                label=f"xcorr vel [step {echo_search_cfg.doppler_freq_step} hz]",
            )
        ax[1, 0].set_xlabel("Time [s]")
        ax[1, 0].set_ylabel("range rate [m/s]")
        ax[1, 0].set_title("Real vs estimated velocity")
        ax[1, 0].legend()

        # velocity delta
        ax[1, 1].plot(t_analysed[inds], dv, marker=".", ls="none", label=r"$\Delta v$")
        ax[1, 1].axhline(np.mean(dv), linestyle="--", color="g", label=r"$\bar{\Delta v}$")
        if include_xcorr:
            dv_xcorr = (
                v_rel[inds] - ((echo.best_doppler / (exp.radar_frequency * 1e6)) * scipy.constants.c)[inds]
            )
            ax[1, 1].plot(
                t_analysed[inds],
                dv_xcorr,
                marker=".",
                ls="none",
                color="orange",
                label=r"$\Delta v [xcorr]$",
            )

        ax[1, 1].axhline(dv_limit, linestyle="--", color="r", label="limit")
        ax[1, 1].axhline(-dv_limit, linestyle="--", color="r")

        ax[1, 1].set_xlabel("Time [s]")
        ax[1, 1].set_ylabel("Delta velocity [m/s]")
        ax[1, 1].set_title("Delta velocity")
        ax[1, 1].legend()

        # SNR:
        pointing_k = spherical.sph_to_cart(
            np.array([out.pointing[0, 0], out.pointing[0, 1], 1]),
            degrees=True,
        )
        current_param = radar_station.beam_parameters.copy()
        current_param.pointing = pointing_k

        pointing_cart = pointing_k.copy().round(decimals=8)
        satellite_cart = satellite_enu[:3, :] / np.linalg.norm(satellite_enu[:3, :], axis=0)
        off_axis_angle = linalg.vector_angle(
            satellite_cart,
            pointing_cart,
            degrees=True,
        )
        gains = radar_station.beam.gain(satellite_cart, current_param)
        gainsdb = 10.0 * np.log10(gains)

        ax[2, 0].plot(
            t_analysed[inds],
            snrdb[inds] / np.nanmax(snrdb[inds]),
            marker=".",
            ls="none",
            color="r",
            label="Normalized Estimated SNR",
        )
        ax[2, 0].plot(
            t_analysed,
            gainsdb / np.nanmax(gainsdb),
            marker=".",
            ls="none",
            color="b",
            label="Normalized Gain (from POD)",
        )

        if expected_snr_db is not None:
            ax[2, 0].plot(
                t_analysed,
                expected_snr_db / np.nanmax(expected_snr_db),
                marker=".",
                ls="none",
                color="m",
                label="Normalized true potential SNR ",
            )

        ax[2, 0].set_xlabel("Time [s]")
        ax[2, 0].set_ylabel("Gain and SNR [1]")
        ax[2, 0].legend()

        # Noise
        nf_vec = np.nanmedian(out.noise_estimate_grid, axis=0)
        nf_vec = nf_vec.reshape((1, nf_vec.size))
        nf_range = np.nanmedian(nf_vec, axis=0)
        ax[2, 1].plot(pro.ranges / 2, nf_range)
        ax[2, 1].set_xlabel("Ranges [m]")
        ax[2, 1].set_ylabel("Median noise power")
        ax[2, 1].set_title("Range dependant noise floor")

        # Assuming constant RCS, transmit power, and system noise:
        # monostatic SNR is proportional to G_tx * G_rx / R**4 = G**2 / R**4
        one_way_range_m = r_rel / 2
        modeled_snr_shape = gains**2 / one_way_range_m**4

        # Recover the noise actually used by analysis to compute SNR,
        # since SNR = P_obs / P_noise - 1. noise_estimate_grid is pre-pooling.
        estimated_noise_power = out.mf_response / (out.snr + 1)
        estimated_signal_power = out.mf_response - estimated_noise_power
        selected_range_indices = np.argmax(out.snr_grid, axis=1)
        raw_noise_power = out.noise_estimate_grid[np.arange(out.t.size), selected_range_indices]
        detected_indices = np.flatnonzero(inds)
        reference_index = detected_indices[np.argmax(modeled_snr_shape[inds])]

        # --- SNR calc plots ---
        fig, ax = plt.subplots(figsize=(12, 6))
        for values, label, style, mask in [
            (estimated_noise_power, "Estimated noise power from SNR", ".-", inds),
            (estimated_signal_power, "Estimated signal power from SNR", ".-", inds),
            (out.snr, "Estimated SNR", ".-", inds),
            (modeled_snr_shape, "Constant-RCS model SNR shape", "k--", np.ones_like(inds)),
            (raw_noise_power, "Estimated noise power", ".", inds),
        ]:
            valid = mask & np.isfinite(values) & (values > 0)
            relative_db = np.full(values.shape, np.nan)
            relative_db[valid] = 10 * np.log10(values[valid] / values[reference_index])
            ax.plot(t_analysed, relative_db, style, label=label)
        ax.axvline(t_analysed[reference_index], color="0.6", linestyle=":", label="Reference index")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Relative power or SNR [dB]")
        ax.set_title("Normalized noise, signal power and SNR")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()

        """ Phase
        ax[2, 0].plot(t_analysed[inds], aligned_p_rel[inds], marker=".", color="g", label="Real phase")
        ax[2, 0].plot(
            t_analysed[inds], aligned_p_est[inds], marker=".", ls="none", color="r", label="Estimated phase"
        )
        ax[2, 0].set_title("Real vs estimated phase")
        ax[2, 0].legend()

        ax[2, 1].plot(t_analysed[inds], dp, marker=".", ls="none", label="|p_delta|")
        ax[2, 1].axhline(np.mean(dp), linestyle="--", color="g", label="mean |p_delta|")
        # ax[2, 1].axhline(np.abs(dv_limit), linestyle="--", color="r", label="limit")
        ax[2, 1].set_xlabel("Time [s]")
        ax[2, 1].set_ylabel("Delta")
        ax[2, 1].set_title("Delta phase")
        ax[2, 1].legend()
        """

        # --- Satellite orbit vs radar position ---

        fig = plt.figure(figsize=plt.figaspect(0.5))
        columns = 3 if sky_temp else 2
        ax = fig.add_subplot(2, columns, 1, projection="3d")

        # Plot the earth
        r_earth = 6371e3
        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 50)
        x_earth = r_earth * np.outer(np.cos(u), np.sin(v))
        y_earth = r_earth * np.outer(np.sin(u), np.sin(v))
        z_earth = r_earth * np.outer(np.ones(np.size(u)), np.cos(v))

        ax.plot_surface(
            x_earth,
            y_earth,
            z_earth,
            color="deepskyblue",
            alpha=0.25,
            edgecolor="none",
            zorder=0,
        )

        ax.plot(pos[0, :], pos[1, :], pos[2, :], "-b")
        arrows_along_3d_line(ax, pos, 6, "b", 0.01)
        ax.plot(satellite_orbit[0, :], satellite_orbit[1, :], satellite_orbit[2, :], "-m")
        ax.plot(radar_station.ecef[0], radar_station.ecef[1], radar_station.ecef[2], ".g")
        pointing_ecef = frames.enu_to_ecef(
            lat=radar_station.lat, lon=radar_station.lon, enu=pointing_cart * 4000e3, degrees=True
        )
        ax.plot(
            [radar_station.ecef[0], radar_station.ecef[0] + pointing_ecef[0]],
            [radar_station.ecef[1], radar_station.ecef[1] + pointing_ecef[1]],
            [radar_station.ecef[2], radar_station.ecef[2] + pointing_ecef[2]],
            "-r",
        )

        # flat distance plot over a larger timspan
        t_long = np.arange(
            start=(start_time - dt.timedelta(minutes=60)).timestamp(),
            stop=(end_time + dt.timedelta(minutes=60)).timestamp(),
            step=cfg.n_ipp * (exp.t_ipp_usec * 1e-6),
        )
        satellite_long_orbit = interpolated_satellite_pos.get_state(t_long)

        r_long, v_long = generate_measurements(
            satellite_long_orbit,
            radar_station.enu(satellite_long_orbit),
            radar_station.enu(satellite_long_orbit),
        )
        ax = fig.add_subplot(2, columns, 2)
        ax.plot(t_long, (r_long / 1000) * 0.5, color="g", label="Satelite range from radar")
        ax.axvline(t_analysed.min(), linestyle="--", color="c", label="Analys start")
        ax.axvline(t_analysed.max(), linestyle="--", color="c", label="Analys end")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Range[m]")
        ax.legend()

        # off-axis angle plot
        ax = fig.add_subplot(2, columns, 3)

        ax2 = ax.twinx()
        ax2.tick_params(axis="y", labelcolor="g")
        ax2.plot(t_analysed, off_axis_angle, color="g", label="Satelite angle from radar pointing")
        ax2.set_ylabel("Off-axis angle [deg]")
        ax.plot(
            t_analysed[inds],
            snrdb[inds] / np.nanmax(snrdb[inds]),
            marker=".",
            ls="none",
            color="r",
            label="Normalized Estimated SNR",
        )
        ax.plot(
            t_analysed,
            gainsdb / np.nanmax(gainsdb),
            marker=".",
            ls="none",
            color="b",
            label="Normalized Gain (from POD)",
        )

        if expected_snr_db is not None:
            ax.plot(
                t_analysed,
                expected_snr_db / np.nanmax(expected_snr_db),
                marker=".",
                ls="none",
                color="m",
                label="Normalized true potential SNR ",
            )

        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Gain and SNR [1]")

        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2)

        # Gain heatmap vs satellite position
        ax = fig.add_subplot(2, columns, 4)
        gain_heatmap(
            radar_station.beam,
            current_param,
            ax=ax,
            min_elevation=87.0,
            cmap=plt.get_cmap("bone"),
        )
        ax.plot(satellite_cart[0, :], satellite_cart[1, :], label="satellite path over gain")
        ax.plot(
            satellite_cart[0, inds],
            satellite_cart[1, inds],
            color="g",
            marker=".",
            ls="none",
            label="Positions detected",
        )

        if sky_temp:
            ax = fig.add_subplot(2, columns, 5)
            delta_times = TimeDelta(np.arange(-3600, 3600, 20), format="sec")
            time = Time(
                np.datetime64(int(out.epoch_us + out.t[0] * 1e6), "us"), format="datetime64", scale="utc"
            )
            gsm = GlobalSkyModel16(freq_unit="Hz", include_cmb=True)
            gsm_map = gsm.generate(exp.radar_frequency * 1e6)

            if progress:
                sky_prog = CommBar(tot=len(delta_times), desc="Sky temperature", multi_process_bar=False)
            else:
                sky_prog = None

            sky_ant_temperature = []
            for delta_t in delta_times:
                tmp = sky_temperature.calculate_antenna_temperature(
                    radar=radar_station,
                    time=time + delta_t,
                    res=300,
                    gsm_map=gsm_map,
                    gsm_nside=gsm.nside,
                )
                sky_ant_temperature.append(tmp)

                if sky_prog:
                    sky_prog.update(1)

            if sky_prog:
                sky_prog.close()

            ax.plot([d.unix for d in (time + delta_times)], sky_ant_temperature, label="K")
            ax.axvline(t_analysed.min(), linestyle="--", color="c", label="Analys start")
            ax.axvline(t_analysed.max(), linestyle="--", color="c", label="Analys end")
            ax.legend()
            ax.set_xlabel("Time")
            ax.set_ylabel("Sky temperature [K]")

        fig.suptitle(f"{method_lib=} vs SENTINEL-{SAT} high precision orbit data")

        # TODO: Ill use local variance until proper uncertainties are done
        range_variances = local_variances(t_analysed[inds], out.ranges[inds], polynomial_degree=3)
        range_rate_variances = local_variances(t_analysed[inds], out.range_rates[inds], polynomial_degree=2)
        fit = fit_trajectory(
            t_analysed[inds],
            out.ranges[inds],
            t_analysed[inds],
            -out.range_rates[inds],
            range_variances=range_variances,
            range_rate_variances=range_rate_variances,
            reference_time=None,
        )
        fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex="col")
        ax[0, 0].plot(t_analysed[inds], out.ranges[inds] * 1e-3, ".", label="Observations")
        ax[0, 0].plot(t_analysed[inds], fit.range(t_analysed[inds]) * 1e-3, label="Fit")
        ax[0, 0].set_ylabel("Range [km]")
        ax[0, 0].legend()
        ax[0, 0].set_title("Range observation vs fit")

        ax[0, 1].plot(t_analysed[inds], out.range_rates[inds] * 1e-3, ".", label="Observations")
        ax[0, 1].plot(t_analysed[inds], -fit.range_rate(t_analysed[inds]) * 1e-3, label="Fit")
        ax[0, 1].set_ylabel("Range-rate [km/s]")
        ax[0, 1].legend()
        ax[0, 1].set_title("Range-rate observation vs fit")

        ax[1, 0].plot(t_analysed[inds], fit.range_residuals, ".")
        ax[1, 0].set(xlabel="Time [s]", ylabel="Range residual [m]")
        ax[1, 0].set_title("Range residuals")

        ax[1, 1].plot(t_analysed[inds], fit.range_rate_residuals, ".")
        ax[1, 1].set(xlabel="Time [s]", ylabel="Range-rate residual [m/s]")
        ax[1, 1].set_title("Range-rate residuals")

        fig.tight_layout()

        # PLot xcorr
        if include_xcorr:
            fig, ax = plt.subplots(2, 2)
            plot_echo_search(ax, exp, echo)
            fig.suptitle("Echo search (xcorr)")
        plt.show()

    tmp_dir.cleanup()

    assert np.abs(np.mean(dr)) < dr_limit, (
        f"Estimated range is far off the real range! limit: {dr_limit} [m] > delta: {np.abs(np.mean(dr))} [m]"
    )
    assert np.abs(np.mean(dv)) < dv_limit, (
        f"Estimated velocity is far off the real velocity! limit: {dv_limit} [m/s] > delta: {np.abs(np.mean(dv))} [m/s]"
    )


def local_variances(
    times: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    polynomial_degree: int,
    window_size: int = 21,
) -> npt.NDArray[np.float64]:
    """Estimate local variance after removing a polynomial trend in actual time
    """
    window_size = min(window_size, values.size)
    degrees_of_freedom = window_size - polynomial_degree - 1
    variances = np.empty_like(values)
    for index in range(values.size):
        start = max(0, min(index - window_size // 2, values.size - window_size))
        window = slice(start, start + window_size)
        local_times = times[window] - times[index]
        local_values = values[window] - values[index]
        coefficients = np.polynomial.polynomial.polyfit(local_times, local_values, polynomial_degree)
        residuals = local_values - np.polynomial.polynomial.polyval(local_times, coefficients)
        variances[index] = np.sum(residuals**2) / degrees_of_freedom
    return variances


def generate_measurements(ecefs, rx_enu, tx_enu):

    tx_range = np.linalg.norm(tx_enu[:3, :], axis=0)
    rx_range = np.linalg.norm(rx_enu[:3, :], axis=0)
    r_sim = tx_range + rx_range
    v_tx = -np.sum(tx_enu[:3, :] * tx_enu[3:, :], axis=0) / tx_range
    v_rx = -np.sum(rx_enu[:3, :] * rx_enu[3:, :], axis=0) / rx_range
    v_sim = v_tx + v_rx

    return r_sim, v_sim


def generate_measurements_alt(ecefs, rx_ecef, tx_ecef):
    index_tuple = (slice(None),) + tuple(None for x in range(len(ecefs.shape) - 1))

    r_tx = tx_ecef[index_tuple] - ecefs[:3, :, ...]
    r_rx = rx_ecef[index_tuple] - ecefs[:3, :, ...]

    tx_range = np.linalg.norm(r_tx, axis=0)
    rx_range = np.linalg.norm(r_rx, axis=0)
    r_sim = tx_range + rx_range
    v_tx = -np.sum(r_tx[:3, :] * ecefs[3:, :], axis=0) / tx_range
    v_rx = -np.sum(r_rx[:3, :] * ecefs[3:, :], axis=0) / rx_range
    v_sim = v_tx + v_rx

    return r_sim, v_sim

    return r_sim, v_sim


def arrows_along_3d_line(
    ax: Axes3D,
    pos: npt.NDArray,
    num_arrows: int = 2,
    colour: str = "blue",
    scale: float = 0.015,
):
    diffs = np.diff(pos, axis=1)
    segment_lengths = np.linalg.norm(diffs, axis=0)
    cum_dist = np.insert(np.cumsum(segment_lengths), 0, 0)

    target_dists = np.linspace(0, cum_dist[-1], num_arrows + 2)[1:-1]
    arrow_pos = np.array([np.interp(target_dists, cum_dist, pos[i, :]) for i in range(3)])
    grad = np.gradient(pos, axis=1)
    arrow_dir = np.array([np.interp(target_dists, cum_dist, grad[i, :]) for i in range(3)])

    norms = np.linalg.norm(arrow_dir, axis=0)
    unit_dir = arrow_dir / norms
    arrow_size = cum_dist[-1] * scale
    arrow_dir_scaled = unit_dir * arrow_size

    arrow_start = arrow_pos - 0.5 * arrow_dir_scaled

    ax.quiver(
        arrow_start[0],
        arrow_start[1],
        arrow_start[2],
        arrow_dir_scaled[0],
        arrow_dir_scaled[1],
        arrow_dir_scaled[2],
        color=colour,
        arrow_length_ratio=0.8,
        linewidth=2,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="dev function for algorithms")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--usr")
    parser.add_argument("--pwd")
    parser.add_argument("--sat", choices=("2B", "3A"), required=True, help="Satellite for the recorded event")
    parser.add_argument("--orbit-path")
    parser.add_argument("--radar-path")
    parser.add_argument("--impl", default="numpy")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--simulated_tx", action="store_true")
    parser.add_argument("--snr_db", default=20.0, type=float)
    parser.add_argument("--include_xcorr", action="store_true")
    parser.add_argument("--true_snr", action="store_true")
    parser.add_argument("--sky_temp", action="store_true")

    args = parser.parse_args()
    test_verify_analysis_orbit_data(
        args.plot,
        (args.sat, args.usr, args.pwd, args.radar_path, args.orbit_path, args.impl),
        (TargetEstimationMethod.fgmf, gmf_cfg.copy(tx_signal_model=args.simulated_tx)),
        args.snr_db,
        args.include_xcorr,
        args.true_snr,
        args.sky_temp,
        args.progress,
    )
