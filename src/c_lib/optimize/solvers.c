#include <math.h>
#include <stdio.h>
#include <stdlib.h>

// Include complex.h first, this binds fftwf_complex directly to native C99 'float complex' types.
#include <complex.h>
#include <fftw3.h>

#include "brent.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

double complex
dtft_fractor_sum(double freq, const fftwf_complex* decoded_signal, const double* full_times, int signal_len) {
    double complex sum = 0.0 + 0.0 * I;
    const double minus_two_pi_f = -2.0 * M_PI * freq;

    for (int n = 0; n < signal_len; n++) {
        double theta = minus_two_pi_f * full_times[n];
        double complex dtft_fractor = cos(theta) + sin(theta) * I;
        sum += dtft_fractor * (double complex)(decoded_signal[n]);
    }
    return sum;
}

double dtft_optimize_fun(double freq, const fftwf_complex* decoded_signal, const double* full_times, int signal_len) {
    double complex fractor_sum = dtft_fractor_sum(freq, decoded_signal, full_times, signal_len);

    // Absolute magnitude
    double real = creal(fractor_sum);
    double imag = cimag(fractor_sum);
    double mag = (real * real) + (imag * imag);  // Faster variant of cabs

    // Return negative magnitude squared (converting maximization to minimization)
    return -mag;
}

typedef struct {
    const fftwf_complex* decoded_signal;
    const double* full_times;
    int signal_len;
} dtft_params;

static double dtft_optimize_wrapper(double freq, void* params) {
    dtft_params* ctx = (dtft_params*)params;

    return dtft_optimize_fun(freq, ctx->decoded_signal, ctx->full_times, ctx->signal_len);
}
double dtft_solve(
    const fftwf_complex* decoded_signal,
    const double* full_times,
    int signal_len,
    double freq_start,
    double freq_end,
    double* fmin_pwr,
    double* phi
) {
    double freq_est = 0.0;
    double value = 0.0;

    dtft_params params = {.decoded_signal = decoded_signal, .full_times = full_times, .signal_len = signal_len};

    value = minimize_scalar_bounded(freq_start, freq_end, &dtft_optimize_wrapper, &params, &freq_est);

    // Power
    *fmin_pwr = -value;

    // Phase estimation
    double complex fractor_sum = dtft_fractor_sum(freq_est, decoded_signal, full_times, signal_len);

    *phi = atan2(cimag(fractor_sum), creal(fractor_sum));

    return freq_est;  // optimized freq
}
