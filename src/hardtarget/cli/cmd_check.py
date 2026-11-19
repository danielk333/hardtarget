"""
The CLI Check functionality, analyses the raw data and extracts relevant parameters for the analysis
configuration.
"""

import argparse
import logging
import tempfile
from pathlib import Path

from radardef import RadarDef
from radardef.types import SourceFormat
from scipy import constants

from hardtarget.process.configuration import get_tx_window
from hardtarget.target_estimation.gmf.types import GMFCfgParams
from hardtarget.types import ParserArgs, SubParser
from hardtarget.utils.range_conversion import SI_to_unit, unit_to_SI

from .commands import add_command

logger = logging.getLogger(__name__)


def range_gates_parser_build(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Adds mandatory and optional positional arguments to the parser."""

    parser.add_argument("path", help="path to source directory with raw data")
    parser.add_argument("--start-range", "-s", default=None, help="Desired starting range in given unit")
    parser.add_argument("--end-range", "-e", default=None, help="Desired ending range in given unit")
    parser.add_argument(
        "--clutter-range",
        "-c",
        default=None,
        help=(
            "Desired clutter location range in given unit, "
            "calculates what range-gate is complexly free of "
            "signal return from that range."
        ),
    )
    parser.add_argument(
        "-u",
        "--unit",
        choices=["m", "km", "R_E", "LD", "AU"],
        help="Unit for start and end ranges",
        default="km",
    )
    parser.add_argument("--tx-delay", type=float, default=0.0, help="TX offset in recorded samples")
    parser.add_argument("-S", "--range-gate-sub-resolution", type=int, default=1)
    parser.add_argument("--frequency-decimation", type=int, default=1)
    return parser


def range_gates_main(args: argparse.Namespace) -> None:
    """Check CLI"""

    with tempfile.TemporaryDirectory() as converted_data_path:
        radar_def = RadarDef()
        source_format = radar_def.get_source_format(args.path)
        if source_format is not SourceFormat.UNKNOWN:
            # Source format is not unknown, thus it is unconverted file
            target_formats = radar_def.available_target_formats(source_format)
            converted_files = radar_def.convert(args.path, target_formats[0], converted_data_path)
            if converted_files is None:
                raise TypeError(f"Not possible to convert the file:  {args.path}")
            filepath = converted_files[0]
        else:
            # File is already converted
            filepath = Path(args.path)

        data_loader = radar_def.load_data(filepath)

        if data_loader is None:
            logger.warning(f"Not possible to read data from path: {args.path}")
            return

    exp = data_loader.exp_def
    cfg = GMFCfgParams(
        tx_delay=args.tx_delay,
        range_gate_sub_resolution=args.range_gate_sub_resolution,
        frequency_decimation=args.frequency_decimation,
    )
    tx_first, tx_stop = get_tx_window(exp, cfg)
    pulse_samples = tx_stop - tx_first
    first_gate = max(0, int(exp.t_rx_start_usec / exp.t_samp_usec) - tx_first)
    last_gate = int(exp.t_rx_end_usec / exp.t_samp_usec) - tx_stop
    meters_per_gate = constants.c / exp.sample_rate

    print(f"File: '{args.path}':")
    print(f" - Padded TX window: IL0 samples [{tx_first}, {tx_stop})")
    print(f" - First range gate: {first_gate}, RX window starts at IL0 sample {tx_first + first_gate}")
    print(f" - Last range gate: {last_gate}, RX window starts at IL0 sample {tx_first + last_gate}")

    for label, value in (("start", args.start_range), ("end", args.end_range), ("clutter", args.clutter_range)):
        if value is None:
            continue
        gate = round(unit_to_SI(float(value), args.unit.lower()) / meters_per_gate)
        if label == "clutter":
            gate += pulse_samples
        distance = SI_to_unit(gate * meters_per_gate, args.unit.lower())
        print(
            f" - Requested {label} two-way range ({distance} {args.unit}): "
            f"IL0 sample {tx_first + gate} (range gate {gate})"
        )
        if not first_gate <= gate <= last_gate:
            raise ValueError(f"{label} range does not fit in the receive interval")


def cuda_parser_build(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Specific cuda parser build"""
    return parser


def cuda_main(args: argparse.Namespace) -> None:
    """Validation of the cuda environment if present"""
    try:
        import hardtarget.target_estimation.gmf.gmf_cuda as gcu

        gcu.print_cuda_devices()
        gcu.test_cuda()
    except ImportError as e:
        print(e)


def accelerations_parser_build(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Adds mandatory and optional positional arguments to the parser."""

    parser.add_argument("minimum_acceleration", type=float, help="Desired acceleration minimum limit [m/s^2]")
    parser.add_argument("maximum_acceleration", type=float, help="Desired acceleration maximum limit [m/s^2]")
    parser.add_argument("integration_time", type=float, help="The largest integration time to consider [s]")
    parser.add_argument("frequency", type=float, help="The radar frequency [MHz]")
    parser.add_argument("--minimum_cycle_resolution", type=float, default=0.2)
    return parser


def accelerations_main(args: argparse.Namespace) -> None:
    lam = constants.c / (args.frequency * 1e6)
    alpha_rate = args.integration_time**2 / 2
    accel_step = args.minimum_cycle_resolution / alpha_rate * lam
    step_num = (args.maximum_acceleration - args.minimum_acceleration) / accel_step
    print("Signal phase acceleration:")
    print(f" - Input frequency: {args.frequency} MHz")
    print(f" - Integration time: {args.integration_time} s")
    print(f" - Maximum acceleration: {args.maximum_acceleration} m/s^2")
    print(f" - Cycle drift at end of integration: {alpha_rate} cycle/(cycle/s^2)")
    print(
        f" - Accelecation step resulting in cycle dift {args.minimum_cycle_resolution:.2f}: {accel_step} m/s^2"
    )
    print(f" - Accelecation steps to cover range: {step_num}")


SOURCES: dict[str, SubParser] = {
    "cuda": SubParser(
        main=cuda_main,
        parser_build=cuda_parser_build,
        parser_args=ParserArgs(description="Check cuda devices and functionality", usage=""),
    ),
    "accelerations": SubParser(
        main=accelerations_main,
        parser_build=accelerations_parser_build,
        parser_args=ParserArgs(description="Check acceleration steps based on limits", usage=""),
    ),
    "range-gates": SubParser(
        main=range_gates_main,
        parser_build=range_gates_parser_build,
        parser_args=ParserArgs(
            description="Check the available range gates (two-way range) of the target DRF", usage=""
        ),
    ),
}


def parser_build(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Adds mandatory and optional positional arguments to the parser."""
    subparsers = parser.add_subparsers(help="hardtarget check types", dest="checktype")
    subparsers.required = True
    for source, sub_parser in SOURCES.items():
        cmd_parser = subparsers.add_parser(source, **sub_parser.parser_args)
        parser_builder = sub_parser.parser_build
        parser_builder(cmd_parser)
    return parser


def main(args: argparse.Namespace) -> None:
    function = SOURCES[args.checktype].main
    logger.info(f"Executing command {args.command} {args.checktype}")
    function(args)


add_command(
    name="check",
    function=main,
    parser_build=parser_build,
    add_parser_args=dict(
        description="Hardtarget check tools",
    ),
)
