"""Process utilities"""

import datetime as dt
import logging
from pathlib import Path

import numpy as np

from hardtarget.constants import AnalysisMethod, MethodAbbreviation
from hardtarget.types import Bounds

logger = logging.getLogger(__name__)


def compute_job_tasks(comm_rank: int, comm_size: int, n_tasks: int) -> list[int]:
    """
    Generates a list of task indexes for given job/rank.

    Args:
        comm_rank: Current jobs id/rank.
        comm_size: Amount of parallel jobs
        n_tasks: Total number of tasks

    Returns:
        List of task indexes for the given job/rank.
    """
    return list(range(comm_rank, n_tasks, comm_size))


def compute_total_tasks(ipp_samps: int, n_ipp: int, num_cohints_per_file: int, bounds: Bounds) -> int:
    """
    Calculates the amount of tasks needed based on how many ipps should be coherently integrated, amount of
    samples for each ipp, the total amount of samples and the wanted amount of coherent integrations per file.

    Args:
        ipp_samps: Amount of interpulse period samples.
        n_ipp: Number or interpulse periods to coherently integrate.
        num_cohints_per_file: Number of coherent integrations per file.
        bounds: Measurement sample start and stop.
    Returns:
        Amount of tasks needed for the process.
    """

    n_tasks = np.ceil(
        np.floor((bounds.end - bounds.start) / (ipp_samps * n_ipp)) / num_cohints_per_file
    ).astype(int)
    return n_tasks


def calculate_tasks(
    comm_rank: int, comm_size: int, n_ipp: int, num_cohints_per_file: int, ipp_samps: int, bounds: Bounds
) -> tuple[list[int], int, int]:
    """
    Calculate the current jobs tasks and coherent integrations.

    Args:
        comm_rank: Current jobs id/rank.
        comm_size: Amount of parallel jobs available
        n_ipp:  Number or interpulse periods to coherently integrate.
        num_cohints_per_file: Number of coherent integrations per file.
        ipp_samps: Samples per interpulse period.
        bounds: Measurement sample start and stop.

    Returns:
        Job tasks for the current job and the jobs coherent integrations
    """

    total_tasks = compute_total_tasks(
        ipp_samps,
        n_ipp,
        num_cohints_per_file,
        bounds,
    )

    job_tasks = compute_job_tasks(comm_rank, comm_size, total_tasks)

    if len(job_tasks) == 0:
        # Most likely more processes than tasks available
        return job_tasks, 0, 0

    job_cohints = (len(job_tasks) - 2) * num_cohints_per_file

    num_cohints = num_cohints_per_file

    file_idx_sample = np.max(job_tasks) * ipp_samps * n_ipp * num_cohints_per_file + bounds.start
    if (file_idx_sample + num_cohints_per_file * ipp_samps * n_ipp) > bounds.end:
        num_cohints = int((bounds.end - file_idx_sample) // (ipp_samps * n_ipp))
    job_cohints += num_cohints
    num_cohints = num_cohints_per_file
    file_idx_sample = np.min(job_tasks) * ipp_samps * n_ipp * num_cohints_per_file + bounds.start
    if file_idx_sample < bounds.start:
        num_cohints = num_cohints_per_file - int((bounds.start - file_idx_sample) // (ipp_samps * n_ipp))
    job_cohints += num_cohints

    total_cohints = int((bounds.end - bounds.start) / (n_ipp * ipp_samps))

    return job_tasks, job_cohints, total_cohints


def get_filepath(
    epoch_unix_us: int, sample_id_us: int, method: AnalysisMethod, sub_directory: str | None = None
) -> Path:
    """
    Generates a file path for a h5 file.

    Args:
        epoch_unix_us: Epoch in unix time of file in microseconds
        sample_id_us: sample time in microseconds

    Returns:
        a filepath based on the epoch and the current sample time
    """
    _dt = dt.datetime.fromtimestamp(epoch_unix_us * 1e-6, dt.timezone.utc)
    time_string = _dt.strftime("%Y-%m-%dT%H-00-00")
    dir = Path(time_string[0:10]) / time_string[11:19]

    if sub_directory:
        dir = dir / sub_directory

    return dir / f"{MethodAbbreviation[method]}-{sample_id_us:08d}.h5"


def sample_interval_to_closest_ipp(sample_bounds: Bounds, ipp_samps: int) -> Bounds:

    start = sample_bounds.start
    if start % ipp_samps != 0:
        start = start - (start % ipp_samps)

    end = sample_bounds.end
    if end % ipp_samps != 0:
        end = end - (end % ipp_samps)

    return Bounds(start, end)


def aligned_ipp_bounds(
    file_bounds: Bounds, ipp_samps: int, samp_offset: int = 0, request: Bounds | None = None
) -> Bounds:
    """Return complete IPPs in experiment coordinates within the file limits"""
    first_sample = file_bounds.start - samp_offset
    first_ipp = -(-first_sample // ipp_samps) * ipp_samps
    end = file_bounds.end - samp_offset
    start = max(0, first_ipp)
    if request is not None:
        start = max(start, request.start)
        end = min(end, request.end)
    return sample_interval_to_closest_ipp(Bounds(start, max(start, end)), ipp_samps)
