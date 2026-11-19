from pathlib import Path

import numpy as np
import pytest

from hardtarget.data_simulation.receiver_chain import (
    MuPost2004Filter,
    get_impresp,
    read_fir,
    triangular_fir_chain,
)

FIR_CONTENT = """\
FIRPAR_VS 0.1
% representative b414d15_gaus.fir parameters
H_STAGES 5
H_DRATE 4
F_TAPS 2
F_ESYM 1
F_DRATE 2
TAP 0 0x29F17 % trailing comments are allowed
TAP 1 0x53E2D
"""


@pytest.fixture
def fir_file(tmp_path: Path) -> Path:
    path = tmp_path / "b414d15_gaus.fir"
    path.write_text(FIR_CONTENT)
    return path


def test_read_fir_hex_taps(fir_file: Path) -> None:
    fir, f_dec, h_dec, h_order = read_fir(fir_file)
    np.testing.assert_array_equal(fir, [0x29F17, 0x53E2D, 0x29F17])
    assert (f_dec, h_dec, h_order) == (3, 5, 5)


def test_get_impresp(fir_file: Path) -> None:
    _, _, taps, decimation = get_impresp(fir_file, 0.05)
    assert decimation == 15
    assert taps.size == 31
    assert taps.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(taps, taps[::-1])



@pytest.mark.parametrize("decimation", [3, 15, 120])
def test_triangular_fir_chain(decimation: int) -> None:
    receiver = triangular_fir_chain(decimation)
    amplitude = 1 + 2j
    # shift an impulse by an integer number of input samples
    # the known triangular response then shares it linearly across two output bins
    for input_samp_offset in range(decimation):
        waveform = np.zeros(8 * decimation, dtype=np.complex128)
        waveform[2 * decimation + input_samp_offset] = amplitude
        fraction = input_samp_offset / decimation
        expected = np.zeros(8, dtype=np.complex128)
        expected[2] = amplitude * (1 - fraction) / decimation
        expected[3] = amplitude * fraction / decimation
        np.testing.assert_allclose(receiver.model(waveform), expected, atol=1e-15)

    constant = np.full(8 * decimation, amplitude)
    np.testing.assert_allclose(receiver.model(constant)[2:], amplitude, atol=1e-14)
    # sanity check
    assert receiver.decimation == decimation
    assert receiver.delay == 1


def test_mu_fractional_delay_compensation() -> None:
    impulse_sample = 3
    waveform = np.zeros(7 * MuPost2004Filter.decimation, dtype=np.complex128)
    waveform[impulse_sample * MuPost2004Filter.decimation] = 1
    response = MuPost2004Filter.model(waveform)

    assert np.argmax(np.abs(response)) == impulse_sample, "MU impulse peak shifted in time"
    # The peak index alone cannot detect a residual fraction of a sample.
    np.testing.assert_allclose(
        response[:impulse_sample],
        response[impulse_sample + 1 :][::-1],
        atol=1e-15,
        rtol=0,
        err_msg="MU impulse response is asymmetric around the input impulse time",
    )
