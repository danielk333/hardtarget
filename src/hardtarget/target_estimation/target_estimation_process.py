"""Generic Target Estimation process"""

import sys
from abc import abstractmethod
from dataclasses import asdict
from pathlib import Path
from typing import Generic, TypeVar

import numpy as np
from scipy import fft

from hardtarget.constants import AnalysisMethod, ConfigSubSection
from hardtarget.process import Process
from hardtarget.process.configuration import extract_config_section, get_ilx_windows, get_tx_window
from hardtarget.target_estimation.types import (
    ExtendedTargetEstimationProParams,
    MFOutArgs,
    MFVariables,
    TargetEstimationCfgParams,
    TargetEstimationProParams,
)
from hardtarget.types import (
    DataItem,
    ExpDef,
    ProParams,
    TargetEstimationLib,
)
from hardtarget.utils import noise
from hardtarget.utils.range_conversion import range_gate_to_range

if (sys.version_info.major, sys.version_info.minor) <= (3, 10):
    pass
else:
    pass

TeLibCfg = TypeVar("TeLibCfg", bound=TargetEstimationCfgParams)
TeLibPro = TypeVar("TeLibPro", bound=ExtendedTargetEstimationProParams)


class TargetEstimationProcess(
    Process[
        TargetEstimationCfgParams,
        TargetEstimationProParams,
        MFVariables,
        MFOutArgs,
        TargetEstimationLib[TeLibCfg, TeLibPro, MFVariables],
    ],
    Generic[TeLibCfg, TeLibPro],
):
    method = AnalysisMethod.target_estimation
    config_section = ConfigSubSection.TARGET_ESTIMATION
    config_sub_section: ConfigSubSection

    def __post_init__(self) -> None:
        """Extract configuration parameters for the specfic child class"""

        if isinstance(self.raw_config, TargetEstimationCfgParams):
            self.cfg_params: TeLibCfg = self.raw_config  # type: ignore[assignment]
        elif not isinstance(self.raw_config, dict):
            self.cfg_params = self.get_lib_specific_conf_params(Path(self.raw_config), self.cfg_params)
        self.pro_params: TeLibPro = self.get_lib_specific_process_params(
            self.exp_def, self.cfg_params, self.pro_params
        )

    def get_lib_specific_conf_params(self, cfg_path: Path, cfg_params: TargetEstimationCfgParams) -> TeLibCfg:

        cfg_type, _, _ = self.get_types()
        d = extract_config_section(
            cfg_path,
            cfg_type=cfg_type,
            section=self.config_sub_section,
            existing_cfg=cfg_params,
            logger=self._logger,
        )

        return cfg_type(**d)  # type: ignore[return-value]

    def get_process_params(
        self, exp_def: ExpDef, cfg_params: TargetEstimationCfgParams, pro_params: ProParams
    ) -> TargetEstimationProParams:
        """
        Calculate Optimize specific process parameters

        Args:
            exp_def: Experiment parameters from measurement file
            cfg_params: Process specific configuration paramters
            pro_params: General process parameters

        Returns:
            Process specific Optimize Process parameters
        """

        def usec_to_samp(usec: int | float) -> int:
            return int(usec / exp_def.t_samp_usec)

        rx_start_samp = usec_to_samp(exp_def.t_rx_start_usec)
        rx_end_samp = usec_to_samp(exp_def.t_rx_end_usec)
        tx_start_samp, tx_end_samp = get_tx_window(exp_def, cfg_params)

        decimated_read_length = np.ceil(
            pro_params.read_length / (cfg_params.frequency_decimation * pro_params.decimation)
        ).astype(np.int64)

        coarse_range_gates = pro_params.range_gates[:: pro_params.decimation]
        subdivisions = cfg_params.range_gate_sub_resolution
        fractional_sample_offsets = np.arange(subdivisions) / subdivisions

        # TX and RX windows both start at the padded, delay-adjusted TX origin.
        # The labels are propagation lags, so there is no extra TX offset here.
        # Expand each coarse gate in template order. Fractional offsets cover
        # one recorded sample, regardless of the step between coarse gates (which makes it a bit
        # useless to combine sub_resolution with range_gate_step > 1).
        # TODO: should this even be an allowed configuration? probably? but warning cus its useless?
        range_gate_samples = []
        for range_gate in coarse_range_gates:
            for sample_offset in fractional_sample_offsets:
                range_gate_samples.append(range_gate + sample_offset)
        full_res_rgs = np.array(range_gate_samples, dtype=np.float64)
        ranges = range_gate_to_range(full_res_rgs, exp_def.sample_rate).astype(np.float64)  # m

        assert np.all(pro_params.range_gates >= 0), "Computed range gates not compatible with stencils"

        _tx_pulse_samps = tx_end_samp - tx_start_samp

        # TODO Il1_rx_window_indices with decimation!
        il0_rgs, il0_rx_window_indices, il1_rx_window_indices = get_ilx_windows(
            exp_def, cfg_params, pro_params
        )

        assert il0_rgs.max() <= rx_end_samp - _tx_pulse_samps, (
            f"end range gate {il0_rgs.max()} cannot be after RX end (-minus tx length) {rx_end_samp - _tx_pulse_samps}"
        )
        assert il0_rgs.max() > rx_start_samp, (
            f"end range gate: {il0_rgs.max()} cannot be before RX start: {rx_start_samp}"
        )
        assert il0_rgs.min() <= rx_end_samp - _tx_pulse_samps, "start range gate cannot be after  RX end"
        assert il0_rgs.min() >= rx_start_samp, (
            f"start range gate: {il0_rgs.min()}  cannot be before RX start: {rx_start_samp}"
        )
        _il0_tx_stencil_indices = np.argwhere(pro_params.tx_stencil).flatten()

        _coh_int_samps = len(_il0_tx_stencil_indices)

        # Decimated signals
        # TODO: this can probably be allowed if we truncate/pad the end or start of the decimated vector
        assert _tx_pulse_samps % cfg_params.frequency_decimation == 0, (
            "Pulse samples should be divisible by decimation to avoid edge effects\n"
            f"tx_pulse_samps / frequency_decimation = {_tx_pulse_samps}/{cfg_params.frequency_decimation} ="
            f"{_tx_pulse_samps / cfg_params.frequency_decimation}"
        )
        assert exp_def.ipp_samps % cfg_params.frequency_decimation == 0, (
            "ipp-samples length not compatible with decimation: "
            f"{exp_def.ipp_samps} % {cfg_params.frequency_decimation} = "
            f"{exp_def.ipp_samps % cfg_params.frequency_decimation}"
        )
        assert _coh_int_samps % cfg_params.frequency_decimation == 0, (
            "range-gate interval not compatible with decimation: "
            f"{_coh_int_samps} % {cfg_params.frequency_decimation} = "
            f"{_coh_int_samps % cfg_params.frequency_decimation}"
        )

        il0_dec_rx_window_indices = (
            il0_rx_window_indices[:: cfg_params.frequency_decimation] // cfg_params.frequency_decimation
        ).astype(np.int32)

        # ---- Velocity related parameters ----

        # frequency vector
        fft_frequencies = fft.fftshift(
            fft.fftfreq(
                decimated_read_length,
                d=(cfg_params.frequency_decimation * pro_params.decimation) / exp_def.sample_rate,
            )
        )  # Hz

        range_rates = (exp_def.wavelength * fft_frequencies).astype(np.float64)

        return TargetEstimationProParams(
            **asdict(pro_params),
            decimated_read_length=decimated_read_length,
            il0_rgs=il0_rgs,
            ranges=ranges,
            il1_rx_window_indices=il1_rx_window_indices,
            il0_rx_window_indices=il0_rx_window_indices,
            il0_dec_rx_window_indices=il0_dec_rx_window_indices,
            range_rates=range_rates,
            fft_frequencies=fft_frequencies,
        )

    @abstractmethod
    def get_lib_specific_process_params(
        self,
        exp_def: ExpDef,
        cfg_params: TeLibCfg,
        pro_params: TargetEstimationProParams,
    ) -> TeLibPro:
        pass

    def stack_vars(self, vars_list: list[MFVariables]) -> MFVariables:
        """Stack the results from the analysis"""

        return MFVariables(
            mf_responses=np.stack([x.mf_responses for x in vars_list], axis=0),
            doppler_frequencies=np.stack([x.doppler_frequencies for x in vars_list], axis=0),
            range_accelerations=np.stack([x.range_accelerations for x in vars_list], axis=0),
            phases=np.stack([x.phases for x in vars_list], axis=0),
            correlation=np.stack([x.correlation for x in vars_list], axis=0),
            noise_power=np.stack([x.noise_power for x in vars_list], axis=0),
            tx_pwr=np.stack([x.tx_pwr for x in vars_list], axis=0),
        )

    def generate_output(
        self,
        all_vars: MFVariables,
        file_idx_sample: int,
        exp_def: ExpDef,
        cfg_params: TargetEstimationCfgParams,
        pro_params: TargetEstimationProParams,
    ) -> MFOutArgs:
        """
        Calculate important parameters from the GMF analysis and generate the output.

        Args:
            all_vars: All cohints analysed data stacked together
            file_idx_sample: File id, sample relative to file start.
            exp_def: Experiment parameters
            cfg_params: Configuration parameters

        Returns:
            Output data
        """
        num_cohints = all_vars.mf_responses.shape[0]
        coh_ints = np.arange(num_cohints)
        noise_power_grid = np.repeat(all_vars.noise_power, cfg_params.range_gate_sub_resolution, axis=1)
        # Calculating signal to noise ratio
        snr_grid = noise.snr(all_vars.mf_responses, noise_power_grid)

        # finding peaks
        r_inds = np.argmax(snr_grid, axis=1)
        snr = snr_grid[coh_ints, r_inds]
        ranges = pro_params.ranges[r_inds]
        range_rate_grid = all_vars.doppler_frequencies * self.exp_def.wavelength
        range_rates = range_rate_grid[coh_ints, r_inds]
        range_accelerations = all_vars.range_accelerations[coh_ints, r_inds]
        phases = all_vars.phases[coh_ints, r_inds]
        mf_response = all_vars.mf_responses[coh_ints, r_inds]
        correlation = all_vars.correlation[coh_ints, r_inds]

        _t_conv = (cfg_params.n_ipp * exp_def.t_ipp_usec) * 1e-6
        t = np.arange(num_cohints) * _t_conv + file_idx_sample * exp_def.t_samp_usec * 1e-6

        pointing_vec = np.zeros((num_cohints, 2), dtype=np.float64)
        for i in range(num_cohints):
            pointing = self.get_pointing(file_idx_sample + i * (cfg_params.n_ipp * exp_def.ipp_samps))
            pointing_vec[i, 0] = pointing.azimuth
            pointing_vec[i, 1] = pointing.elevation

        return MFOutArgs(
            n_cohints=num_cohints,
            mf_response_grid=all_vars.mf_responses,
            noise_power_grid=noise_power_grid,
            snr_grid=snr_grid,
            range_rate_grid=range_rate_grid,
            range_acceleration_grid=all_vars.range_accelerations,
            phase_grid=all_vars.phases,
            correlation_grid=all_vars.correlation,
            tx_pwr=all_vars.tx_pwr,
            pointing=pointing_vec,
            snr=snr,
            ranges=ranges,
            range_rates=range_rates,
            range_accelerations=range_accelerations,
            phases=phases,
            mf_response=mf_response,
            correlation=correlation,
            epoch_us=int(self.data.epoch_bounds[0]),
            t=t,
        )

    def define_h5_vars(self, output: MFOutArgs) -> dict[str, DataItem]:
        """
        Appends specifications to the MF output, such as dimensions, long names, units and more.

        Args:
            output: The output from the analysis

        Returns:
            A dictionary containing the output with attributes such as dimensions, long names and units.
        """

        str_dims_num_cohints_per_file = f"{output.n_cohints=}".split("=")[0].split(".")[1]
        str_t = f"{output.t=}".split("=")[0].split(".")[1]
        return {
            str_dims_num_cohints_per_file: DataItem(
                data=output.n_cohints,
                long_name="Number of cohints per file",
                scale=True,
            ),
            f"{output.mf_response_grid=}".split("=")[0].split(".")[1]: DataItem(
                data=output.mf_response_grid,
                dims=[(str_dims_num_cohints_per_file, str_t), (str_dims_num_cohints_per_file, "r")],
                long_name="Generalized Matched Filter output values",
            ),
            f"{output.snr_grid=}".split("=")[0].split(".")[1]: DataItem(
                data=output.snr_grid,
                dims=[(str_dims_num_cohints_per_file, str_t), (str_dims_num_cohints_per_file, "r")],
                long_name="SNR output values",
            ),
            f"{output.range_rate_grid=}".split("=")[0].split(".")[1]: DataItem(
                data=output.range_rate_grid,
                dims=[(str_dims_num_cohints_per_file, str_t), (str_dims_num_cohints_per_file, "r")],
                # TODO: update the long names descriptions, we no longer allow output
                # with no reduction, should be
                long_name="If range_rate is reduced, contains the best range rate for each left over axis TODO NOT CORRECT",
                units="m/s",
            ),
            f"{output.range_acceleration_grid=}".split("=")[0].split(".")[1]: DataItem(
                data=output.range_acceleration_grid,
                dims=[(str_dims_num_cohints_per_file, str_t), (str_dims_num_cohints_per_file, "r")],
                # TODO: update the long names descriptions, we no longer allow output
                # with no reduction, should be
                long_name="If acceleration is reduced, contains the best acceleration "
                "index for each left over axis",
                units="m/s²",
            ),
            f"{output.phase_grid=}".split("=")[0].split(".")[1]: DataItem(
                data=output.phase_grid,
                dims=[(str_dims_num_cohints_per_file, str_t), (str_dims_num_cohints_per_file, "r")],
                long_name="Phase",
                units="rad",
            ),
            f"{output.correlation_grid=}".split("=")[0].split(".")[1]: DataItem(
                data=output.correlation_grid,
                dims=[(str_dims_num_cohints_per_file, str_t), (str_dims_num_cohints_per_file, "r")],
                long_name="Correlation",
            ),
            f"{output.noise_power_grid=}".split("=")[0].split(".")[1]: DataItem(
                data=output.noise_power_grid,
                dims=[(str_dims_num_cohints_per_file, "len rx")],
                long_name="Range dependant noise floor ",
            ),
            f"{output.tx_pwr=}".split("=")[0].split(".")[1]: DataItem(
                data=output.tx_pwr,
                dims=[(str_dims_num_cohints_per_file, str_t)],
                long_name="Transmitted signal power",
            ),
            f"{output.snr=}".split("=")[0].split(".")[1]: DataItem(
                data=output.snr,
                dims=[(str_dims_num_cohints_per_file, "1")],
                long_name="SNR at peak GMF",
            ),
            f"{output.ranges=}".split("=")[0].split(".")[1]: DataItem(
                data=output.ranges,
                dims=[(str_dims_num_cohints_per_file, "1")],
                long_name="Range at peak GMF",
                units="m",
            ),
            f"{output.range_rates=}".split("=")[0].split(".")[1]: DataItem(
                data=output.range_rates,
                dims=[(str_dims_num_cohints_per_file, "1")],
                long_name="Range rate at peak GMF",
                units="m/s",
            ),
            f"{output.range_accelerations=}".split("=")[0].split(".")[1]: DataItem(
                data=output.range_accelerations,
                dims=[(str_dims_num_cohints_per_file, "1")],
                long_name="Acceleration at peak GMF",
                units="m/s²",
            ),
            f"{output.mf_response=}".split("=")[0].split(".")[1]: DataItem(
                data=output.mf_response,
                dims=[(str_dims_num_cohints_per_file, "1")],
                long_name="Peak GMF",
            ),
            f"{output.phases=}".split("=")[0].split(".")[1]: DataItem(
                data=output.phases,
                dims=[(str_dims_num_cohints_per_file, "1")],
                long_name="Phase at peak GMF",
                units="rad",
            ),
            f"{output.correlation=}".split("=")[0].split(".")[1]: DataItem(
                data=output.correlation,
                dims=[(str_dims_num_cohints_per_file, "1")],
                long_name="Correlation at peak GMF",
            ),
            f"{output.pointing=}".split("=")[0].split(".")[1]: DataItem(
                data=output.pointing,
                dims=[(str_dims_num_cohints_per_file, "2")],
                long_name="Radar pointing data (azimuth, elevation)",
                units="[azimuth, elevation]",
            ),
            f"{output.epoch_us=}".split("=")[0].split(".")[1]: DataItem(
                data=output.epoch_us,
                long_name="Epoch of the first data sample of the measurement",
                scale=True,
                units="us",
            ),
            str_t: DataItem(
                data=output.t,
                long_name="time vector relative to epoch_us",
                scale=True,
                units="s",
            ),
        }
