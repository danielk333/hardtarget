"""
Triangular FIR useful for testing

```
python docs/examples/simulation/triangular_fir_receiver.py
```
"""

import numpy as np
from matplotlib import pyplot as plt

from hardtarget.data_simulation.receiver_chain import triangular_fir_chain

decimation = 15
receiver = triangular_fir_chain(decimation)
adc_samples = np.arange(20 * decimation)
output_samples = np.arange(20)

fig, axes = plt.subplots(2, 1)
for inp_sample_offset in [0, decimation // 3, 2 * decimation // 3]:
    pulse = np.zeros(adc_samples.size, dtype=np.complex128)
    pulse[5 * decimation + inp_sample_offset] = 1 + 1j
    received = receiver.model(pulse)
    label = f"input sample delay {inp_sample_offset} ({inp_sample_offset / decimation:g} output samples)"
    axes[0].plot(adc_samples / decimation, pulse.real, ".-", label=label)
    axes[1].plot(output_samples, received.real, ".-", label=label)

axes[0].set(ylabel="Amplitude", title="Integer input sample delays before triangular FIR and decimation")
axes[1].set(xlabel="Time in output samples", ylabel="Filtered amplitude")
for ax in axes:
    ax.set_xlim(4, 8)
    ax.legend()
plt.show()
