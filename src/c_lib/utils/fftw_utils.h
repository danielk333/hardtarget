#include <fftw3.h>
void compute_decoded_signal(
    fftwf_complex* decoded_signal,
    const float* tx,
    int tx_len,
    const float* rx,
    int sub_res,
    int sub_res_len,
    int rg,
    const int* rx_window
);

void decimate_echo_signal(
    fftwf_complex* echo,
    int echo_len,
    const fftwf_complex* decoded_signal,
    int tx_len,
    int decimation
);

void compute_echo_signal(
    fftwf_complex* echo,
    int echo_len,
    float* tx,
    int tx_len,
    float* rx,
    int rx_len,
    int sub_res,
    int sub_res_len,
    int decimation,
    int rg,
    int* rx_window
);
double compute_echo_power(fftwf_complex* echo, int echo_len);
void multiply_acc_phasors(
    fftwf_complex* in,
    fftwf_complex* echo,
    int echo_len,
    const fftwf_complex* acc_phasors,
    int phasor_index,
    int* dec_rx_inds,
    int drg
);
void array_acc_multiply(fftwf_complex* arr1, int arr_len, float* acc_phasors, int phasor_index, fftwf_complex* out);
void compute_phase_difference(
    fftwf_complex* in,
    int dec_signal_len,
    fftwf_complex* in_tau,
    int dec_tau_samp,
    fftwf_complex* echo,
    int echo_len,
    int* dec_rx_inds,
    int drg
);
int find_fftwf_peak(fftwf_complex* arr, int len);
void fft_shift_1d(fftwf_complex* data, int len);
double calc_median_wirth(fftwf_complex* ft, int n, float* scratch);
double
estimate_noise_floor(fftwf_complex* ft, int n, int peak_index, float peak_threshold, int guard_cells, float* scratch);
void compensate_doppler_drift(
    fftwf_complex* out,
    const fftwf_complex* in,
    const double* t,
    float acceleration,
    float wavelength,
    int length
);
double compute_signal_energy(float* signal, int length, int stride, int offset, const int* indices);
float compute_correlation(
    const fftwf_complex* signal,
    const double* t,
    int length,
    double doppler_freq,
    double norm_product
);
float compute_phase(const fftwf_complex* signal, const double* t, int length, double doppler_freq);
void compute_acceleration_phasor(
    fftwf_complex* phasor,
    const double* times,
    double acceleration,
    int length,
    float wavelength,
    int frequency_decimation
);
void compute_acceleration_phasors(
    fftwf_complex* phasors,
    const double* times,
    const double* accelerations,
    int n_accs,
    int length,
    float wavelength,
    int frequency_decimation
);
