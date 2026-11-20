
#include <complex.h>
#include <fftw3.h>

double complex dtft_fractor_sum(double freq, const fftwf_complex* decoded_signal, const double* full_times, int signal_len);
double dtft_optimize_fun(double freq, const fftwf_complex* decoded_signal, const double* full_times, int signal_len);
double dtft_solve(
    const fftwf_complex* decoded_signal,
    const double* full_times,
    int signal_len,
    double freq_start,
    double freq_end,
    double* fmin_pwr,
    double* phi
) ;
