"""
Main module for configuring the analysis of the input data and calculating the
relevant parameters needed for analysis.
"""

# TODO: the current analysis might not handle partial codes, add this functionality

import configparser
import logging
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from hardtarget.constants import AnalysisMethod, ConfigSubSection, MethodLib
from hardtarget.types import CfgParams, ExpDef, GenericCfg, Impl, IsDataclass, ProParams


def extract_config_section(
    cfg_pth: Path,
    cfg_type: type[IsDataclass],
    section: str | None = None,
    existing_cfg: CfgParams | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """
    Extract a specific section from the given .ini file, if a exising config the new section will be
    appended upon it.

    Args:
        cfg_pth: Path to config
        cfg_type: Config type
        section(optional): Config section to extract data from, if none specified extraction will be done from all sections
        existing_cfg (optional): Existing configuration that shold be extended

    Returns:
        Dictionary of key value format of the given config
    """

    if existing_cfg is not None:
        default_dict = asdict(cfg_type(**asdict(existing_cfg)))
    else:
        default_dict = asdict(cfg_type())

    if not cfg_pth.exists():
        raise FileNotFoundError(f"Config file '{cfg_pth}' does not exist")
    if cfg_pth.is_dir():
        raise IsADirectoryError(f"Config file '{cfg_pth}' is a directory")

    config = configparser.ConfigParser()
    config.read(cfg_pth)

    if section and section in config:
        iter_keys = {section: list(config[section].keys())}
    else:
        section = None
        iter_keys = {section: config.options(section) for section in config.sections()}

    try:
        for cfg_section, keys in iter_keys.items():
            for key in keys:
                if key not in default_dict and section:
                    raise ValueError(f"'{key}' option found in config file is not a valid config parameter")
                elif key not in default_dict and not section:
                    continue
                # Convert values to specific types
                if isinstance(default_dict[key], bool):
                    default_dict[key] = config.getboolean(cfg_section, key)
                elif isinstance(default_dict[key], int):
                    default_dict[key] = config.getint(cfg_section, key)
                elif isinstance(default_dict[key], float):
                    default_dict[key] = config.getfloat(cfg_section, key)
                elif isinstance(default_dict[key], tuple):
                    tuple_types = [type(i) for i in default_dict[key]]
                    default_dict[key] = tuple(
                        tuple_types[i](k.strip())
                        for i, k in enumerate(config.get(cfg_section, key)[1:-1].split(","))
                    )
                else:
                    # string
                    default_dict[key] = config.get(cfg_section, key).strip("'").strip('"')
    except KeyError:
        if logger:
            logger.debug(f"No subsection {section} available in config file, default values will be used")

    return default_dict


def extract_config_from_dict(d: dict, cfg_type: type[GenericCfg]) -> GenericCfg:
    new_dict = {}
    for field in fields(cfg_type):
        if field.name in d:
            new_dict[field.name] = d[field.name]

    return cfg_type(**new_dict)


def load_config_params(configfile: Path | str) -> CfgParams:
    """
    Load config parameters from the processing section.

    Args:
        configfile: Path to configfile

    Returns:
        Dataclass containing the configuration information.

    """

    cfg_pth = Path(configfile)
    d = extract_config_section(cfg_pth, section=ConfigSubSection.PROCCESSING, cfg_type=CfgParams)
    return CfgParams(**d)


def extract_config_params_from_derived_object(cfg_derived: CfgParams) -> CfgParams:
    """
    From a derived class extract the fields from the base class, this to extract the non process related
    parameters.

    Args:
        cfg_derived: Any class that inherits from CfgParams

    Returns:
        Configuration parameters only relevant to the base class
    """

    derived = asdict(cfg_derived)

    base = {}
    for key in fields(CfgParams):
        base[key.name] = derived[key.name]

    return CfgParams(**base)


def compute_process_params(
    exp_def: ExpDef,
    cfg_params: CfgParams,
    analysis_method: AnalysisMethod,
    method_lib: MethodLib,
    implementation: Impl,
) -> ProParams:
    """
    Computes the processing parameters from the experiment and configuration parameters.

    Args:
        exp_def: Experiment parameters from dataloader
        cfg_params: Configuration parameters from user
        analysis_method: Method to use during analysis
        method_lib: Specific library used

    Returns:
        Process parameters derived from the given input
    """

    def usec_to_samp(usec: int | float) -> int:
        return int(usec / exp_def.t_samp_usec)

    # ---- Read length ----
    read_length = (cfg_params.n_ipp + cfg_params.ipp_offset) * exp_def.ipp_samps

    # ---- signal indexing ----
    rx_stencil = np.full((read_length,), False, dtype=bool)
    tx_stencil = np.full((read_length,), False, dtype=bool)

    # ---- start and end samples ----
    rx_end_samp = usec_to_samp(exp_def.t_rx_end_usec)
    tx_start_samp = usec_to_samp(exp_def.t_tx_start_usec)
    tx_end_samp = usec_to_samp(exp_def.t_tx_end_usec)
    tx_pulse_samps = tx_end_samp - tx_start_samp

    # ---- Range gates ----

    # Sample index in ipp
    # TODO: i removed the +1 at _il0_rgs_min, because thats how i got range to line up in the
    # stand-alone example but someone needs to review our conventions _again_ to make sure this
    # makes sense and is consistent troughout the code and not a "two wrongs made an accidental
    # right" thing
    #
    # If not having +1 the default start at -1? Added temp fix
    _il0_rgs_min = tx_start_samp
    _il0_rgs_max = rx_end_samp - tx_pulse_samps
    _il0_min_range_gate = cfg_params.min_range_gate
    _il0_min_range_gate += _il0_rgs_min if cfg_params.max_range_gate >= 0 else _il0_rgs_min + 1
    _il0_max_range_gate = cfg_params.max_range_gate
    _il0_max_range_gate += _il0_rgs_min if cfg_params.max_range_gate >= 0 else _il0_rgs_max

    min_range_gate = _il0_min_range_gate - _il0_rgs_min
    max_range_gate = _il0_max_range_gate - _il0_rgs_min

    # Samples traveled
    range_gates = np.arange(
        min_range_gate,
        max_range_gate,
        cfg_params.range_gate_step,
        dtype=np.int32,
    )

    # TODO: Make this more configurable
    if cfg_params.pre_filter_decimation:
        decimation = exp_def.baud_length_usec // (exp_def.t_samp_usec * 2)
    else:
        decimation = 1

    rel_rgs = (range_gates - cfg_params.min_range_gate)[::decimation] // decimation

    # --- Signal stencils ----
    for k in range(cfg_params.n_ipp):
        # start of pulse within range-gates, thus include also the entire pulse at the end
        _rx0 = (k + cfg_params.ipp_offset) * exp_def.ipp_samps + _il0_min_range_gate
        _rx1 = (k + cfg_params.ipp_offset) * exp_def.ipp_samps + _il0_max_range_gate + tx_pulse_samps
        rx_stencil[_rx0:_rx1] = True

        _tx0 = k * exp_def.ipp_samps + tx_start_samp
        _tx1 = k * exp_def.ipp_samps + tx_end_samp
        tx_stencil[_tx0:_tx1] = True

    return ProParams(
        method=analysis_method,
        method_lib=method_lib,
        implementation=implementation,
        read_length=read_length,
        range_gates=range_gates,
        rel_rgs=rel_rgs,
        rx_stencil=rx_stencil,
        tx_stencil=tx_stencil,
        decimation=decimation,
    )


def get_ilx_windows(
    exp_def: ExpDef, cfg_params: CfgParams, pro_params: ProParams
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    rx_end_samp = int(exp_def.t_rx_end_usec / exp_def.t_samp_usec)
    tx_start_samp = int(exp_def.t_tx_start_usec / exp_def.t_samp_usec)
    tx_end_samp = int(exp_def.t_tx_end_usec / exp_def.t_samp_usec)

    _tx_pulse_samps = tx_end_samp - tx_start_samp

    # range gates are relative to tx start + 1
    # TODO: this is one of the parts of not handling partial codes
    _il0_rgs_min = tx_start_samp + 1
    _il0_rgs_max = rx_end_samp - _tx_pulse_samps
    _il0_max_range_gate = cfg_params.max_range_gate
    _il0_max_range_gate += _il0_rgs_min if cfg_params.max_range_gate >= 0 else _il0_rgs_max
    _il0_min_range_gate = cfg_params.min_range_gate
    _il0_min_range_gate += _il0_rgs_min

    il0_rgs = np.arange(_il0_min_range_gate, _il0_max_range_gate, cfg_params.range_gate_step, dtype=np.int32)

    _il0_rx_stencil_indices = np.argwhere(pro_params.rx_stencil).flatten()

    # cyclic range gate selector - in the index space of stenciled RX signals
    # TODO: this can be generalized for a-periodic codes ect
    _base_rx_window = np.arange(_tx_pulse_samps, dtype=np.int32)
    _d_window = _tx_pulse_samps + len(pro_params.range_gates)
    _il1_rx_window_blocks = [_base_rx_window + ind * _d_window for ind in range(cfg_params.n_ipp)]
    il1_rx_window_indices = np.concatenate(_il1_rx_window_blocks, dtype=np.int32)
    il0_rx_window_indices = _il0_rx_stencil_indices[il1_rx_window_indices].astype(np.int32)

    # Compensate for eventual decimation
    il0_rgs = il0_rgs[:: pro_params.decimation] // pro_params.decimation
    il1_rx_window_indices = il1_rx_window_indices[:: pro_params.decimation] // pro_params.decimation
    il0_rx_window_indices = il0_rx_window_indices[:: pro_params.decimation] // pro_params.decimation
    return il0_rgs, il0_rx_window_indices, il1_rx_window_indices
