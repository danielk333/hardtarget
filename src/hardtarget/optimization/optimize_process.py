"""General Matched Filter Optimization Process"""

from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np

from hardtarget.constants import AnalysisMethod, ConfigSubSection, Impl, OptimizationMethod
from hardtarget.optimization import get_optimize_lib
from hardtarget.optimization.types import (
    MFOptimizeOutArgs,
    MFOptimizeVariables,
    OptimizeCfgParams,
    OptimizeProParams,
    OptStart,
)
from hardtarget.process import Process
from hardtarget.process.configuration import get_ilx_windows
from hardtarget.target_estimation.gmf import GMFCfgParams
from hardtarget.target_estimation.types import MFOutArgs
from hardtarget.types import (
    DataItem,
    ExpDef,
    MethodLib,
    OptimizeLib,
    ProParams,
)
from hardtarget.utils.h5_tools import get_analysed_h5_files


class OptimizeProcess(
    Process[OptimizeCfgParams, OptimizeProParams, MFOptimizeVariables, MFOptimizeOutArgs, OptimizeLib]
):
    method = AnalysisMethod.optimize
    config_section = ConfigSubSection.OPTIMIZATION

    def get_analysis_lib(
        self, lib: MethodLib | None, impl: Impl | None
    ) -> tuple[OptimizeLib, OptimizationMethod, Impl]:
        return get_optimize_lib(lib, impl)

    def __post_init__(self) -> None:
        estimated_data = Path(self.cfg_params.path).resolve()
        # If output directory is the same as source, add data
        if str(estimated_data.parent) == str(self.output_dir):
            self.store_mode = "a"
            self.store_params = False

        # Extract all already analysed files
        paths = get_analysed_h5_files(estimated_data)
        paths.sort()
        self.sorted_mf_files = paths

        # Verify optimization is running on the correct data
        with h5py.File(self.sorted_mf_files[0], "r") as hf:
            method = AnalysisMethod(hf[f"{ProParams.method=}".split("=")[0].split(".")[1]].asstr()[()])
            if method != AnalysisMethod.target_estimation:
                raise ValueError(
                    f"It is only possible to run optimization on a previous target estimation analysis, not on {method}"
                )
            try:
                self.sub_resolution: int = int(
                    hf[GMFCfgParams.__name__][
                        f"{GMFCfgParams.range_gate_sub_resolution=}".split("=")[0].split(".")[1]
                    ][()]
                )
                # Extract sample relative to file start
                self.mf_sample_start: int = int(
                    (self.data.epoch_bounds[0] - int(hf["OutArgs"]["epoch_us"][()]))
                    / self.exp_def.t_samp_usec
                )
            except KeyError:
                raise ValueError("Optimization is only compatible with a previous gmf analysis")

    def load_analysed_cohint(self, start_sample: int) -> OptStart:
        """
        Extract range, velocity and acceleration estimation from a specific cohint based on the start_sample
        from a previous analysis

        Args:
            start_sample: start sample to be analysed, cohint will be calculated from this
        Returns:
            Range, velocity and acceleration estimation from previous analysis for the specific cohint
        """

        # TODO: this might be wrong now with sample offsets and such
        relative_sample_index = start_sample - self.mf_sample_start
        samples_per_cohint = self.exp_def.ipp_samps * self.cfg_params.n_ipp
        samples_per_file = samples_per_cohint * self.cfg_params.num_cohints_per_file
        file_id = relative_sample_index // samples_per_file
        cohind = (start_sample - (file_id * samples_per_file)) // samples_per_cohint

        with h5py.File(self.sorted_mf_files[file_id], "r") as hf:
            # TODO: Should r/v/a_vec from all files be read at start and loaded to RAM to access it faster?
            opt_start = OptStart(
                ranges=hf["OutArgs"][f"{MFOutArgs.ranges=}".split("=")[0].split(".")[1]][cohind],  # type: ignore[misc]
                range_rates=hf["OutArgs"][f"{MFOutArgs.range_rates=}".split("=")[0].split(".")[1]][cohind],  # type: ignore[misc]
                range_accelerations=hf["OutArgs"][
                    f"{MFOutArgs.range_accelerations=}".split("=")[0].split(".")[1]  # type: ignore[misc]
                ][cohind],
                noise_power=hf["OutArgs"][f"{MFOutArgs.noise_power_grid=}".split("=")[0].split(".")[1]][  # type: ignore[misc]
                    cohind
                ],
                t=hf["OutArgs"][f"{MFOutArgs.t=}".split("=")[0].split(".")[1]][cohind],
            )

        return opt_start

    def get_process_params(
        self, exp_def: ExpDef, cfg_params: OptimizeCfgParams, pro_params: ProParams
    ) -> OptimizeProParams:
        """
                Calculate Optimize specific process parameters

        Args:
            exp_def: Experiment parameters from measurement file
            cfg_params: Process specific configuration paramters
            pro_params: General process parameters
        Returns:
            Process specific Optimize Process parameters
        """

        _, il0_rx_window_indices, _ = get_ilx_windows(exp_def, cfg_params, pro_params)

        return OptimizeProParams(**asdict(pro_params), il0_rx_window_indices=il0_rx_window_indices)

    def analyse_ipps(self, start_sample: int) -> MFOptimizeVariables:
        """
        Analyse the interpulse periods from start sample with the choosen optimize method

        Args:
            start_sample: sample index to start analysis at.

        Returns:
            Outcome of optimize analysis
        """

        tx, _, ipp = self.get_data(
            start_sample, self.pro_params.read_length, sub_resolution=self.sub_resolution
        )

        # conjugate, so that when matched filtering, it will cancel out phase of transmit waveform.
        # scale transmit waveform to unity power
        tx_pwr = np.sum(np.abs(tx) ** 2.0)
        tx_amp = np.sqrt(tx_pwr)
        tx = np.conj(tx) / tx_amp

        opt_start = self.load_analysed_cohint(start_sample)

        gmf_vars = MFOptimizeVariables(
            ranges_opt=np.array([opt_start.ranges], dtype=np.float64),
            range_rates_opt=np.array([opt_start.range_rates], dtype=np.float64),
            range_accelerations_opt=np.array([opt_start.range_accelerations], dtype=np.float64),
            mf_opt_response=np.zeros((1,), dtype=np.float64),
            noise_power=np.array([opt_start.noise_power]),
            t=np.array([opt_start.t]),
        )

        if tx_amp > self.cfg_params.tx_amp_limit:
            ranges_opt, range_rates_opt, range_accelerations_opt, mf_opt_response = self.lib(
                tx[:, 0],  # TODO: How to handle sub resolution
                ipp,
                self.exp_def,
                self.cfg_params,
                self.pro_params,
                opt_start.ranges,
                opt_start.range_rates,
                opt_start.range_accelerations,
            )
            return MFOptimizeVariables(
                ranges_opt=np.asarray(ranges_opt),
                range_rates_opt=np.asarray(range_rates_opt),
                range_accelerations_opt=np.asarray(range_accelerations_opt),
                mf_opt_response=np.asarray(mf_opt_response),
                noise_power=np.asarray(opt_start.noise_power),
                t=np.asarray(opt_start.t),
            )

        return gmf_vars

    def stack_vars(self, vars_list: list[MFOptimizeVariables]) -> MFOptimizeVariables:
        """Stack the results from the analysis"""

        return MFOptimizeVariables(
            ranges_opt=np.stack([x.ranges_opt for x in vars_list], axis=0),
            range_rates_opt=np.stack([x.range_rates_opt for x in vars_list], axis=0),
            range_accelerations_opt=np.stack([x.range_accelerations_opt for x in vars_list], axis=0),
            mf_opt_response=np.stack([x.mf_opt_response for x in vars_list], axis=0),
            noise_power=np.stack([x.noise_power for x in vars_list], axis=0),
            t=np.stack([x.t for x in vars_list], axis=0),
        )

    def generate_output(
        self,
        all_vars: MFOptimizeVariables,
        file_idx_sample: int,
        exp_def: ExpDef,
        cfg_params: OptimizeCfgParams,
        pro_params: OptimizeProParams,
    ) -> MFOptimizeOutArgs:
        """
        Restructures the data to a out args object

        Args:
            all_vars: All cohints analysed data stacked together
            file_idx_sample: File id, microseconds since epoch.
            exp_def: Experiment parameters
            cfg_params: Configuration parameters

        Returns:
            Output data
        """

        return MFOptimizeOutArgs(
            ranges_opt=all_vars.ranges_opt,
            range_rates_opt=all_vars.range_rates_opt,
            range_accelerations_opt=all_vars.range_accelerations_opt,
            mf_opt_response=all_vars.mf_opt_response,
            noise_power=all_vars.noise_power,
            t=all_vars.t,
            epoch_us=int(self.data.epoch_bounds[0]),
        )

    def define_h5_vars(self, output: MFOptimizeOutArgs) -> dict[str, DataItem]:
        """
        Appends specifications to the optimize output, such as dimensions, long names, units and more.

        Args:
            output: The output from the analysis

        Returns:
            A dictionary containing the output with attributes such as dimensions, long names and units.
        """
        return {
            f"{output.ranges_opt=}".split("=")[0].split(".")[1]: DataItem(
                data=output.ranges_opt,
                # dims=[("num_cohints_per_file", "t")], #TODO
                long_name="Fine tuned range",
            ),
            f"{output.range_rates_opt=}".split("=")[0].split(".")[1]: DataItem(
                data=output.range_rates_opt,
                # dims=[("num_cohints_per_file", "t")], #TODO
                long_name="Fine tuned range-rate",
            ),
            f"{output.range_accelerations_opt=}".split("=")[0].split(".")[1]: DataItem(
                data=output.range_accelerations_opt,
                # dims=[("num_cohints_per_file", "t")], #TODO
                long_name="Fine tuned acceleration",
            ),
            f"{output.mf_opt_response=}".split("=")[0].split(".")[1]: DataItem(
                data=output.mf_opt_response,
                # dims=[("num_cohints_per_file", "t")], #TODO
                long_name="Generalized Matched Filter fine tuned peak output values",
            ),
            f"{output.noise_power=}".split("=")[0].split(".")[1]: DataItem(
                data=output.noise_power,
                # dims=[(str_dims_num_cohints_per_file, str_t), (str_ranges, "r")],
                long_name="Range dependant noise power",
            ),
            f"{output.epoch_us=}".split("=")[0].split(".")[1]: DataItem(
                data=output.epoch_us,
                long_name="Epoch of the first data sample of the measurement",
            ),
            f"{output.t=}".split("=")[0].split(".")[1]: DataItem(
                data=output.t,
                long_name="time vector relative to epoch_us",
                scale=True,
            ),
        }
