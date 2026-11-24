#include <math.h>
#include <stdio.h>
#include <stdlib.h>

// Include complex.h first, this binds fftwf_complex directly to native C99 'float complex' types.
#include <complex.h>
#include <fftw3.h>

#include "brent.h"
#include "nelder_mead.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ------- DOPPLER --------
/*
double complex
dtft_fractor_sum(double freq, const fftwf_complex* decoded_signal, const double* full_times, int signal_len) {
    if (signal_len == 0) {
        return 0.0 + 0.0 * I;
    }

    const double omega = -2.0 * M_PI * freq;

    // Initial complex rotation
    const double theta0 = omega * full_times[0];

    double pr = cos(theta0);
    double pi = sin(theta0);

    // Rotation between consecutive samples
    const double dt = full_times[1] - full_times[0];
    const double theta_step = omega * dt;

    const double qr = cos(theta_step);
    const double qi = sin(theta_step);

    double sum_real = 0.0;
    double sum_imag = 0.0;

    for (int n = 0; n < signal_len; n++) {
        const double xr = crealf(decoded_signal[n]);
        const double xi = cimagf(decoded_signal[n]);

        // Complex multiplication: p * x
        sum_real += pr * xr - pi * xi;
        sum_imag += pr * xi + pi * xr;

        // Calculate next rotation: p = p * q
        const double next_pr = pr * qr - pi * qi;
        const double next_pi = pr * qi + pi * qr;

        pr = next_pr;
        pi = next_pi;

        // Periodically correct floating-point drift
        if ((n & 127) == 127) {
            const double inv_norm = 1.0 / hypot(pr, pi);
            pr *= inv_norm;
            pi *= inv_norm;
        }
    }

    return sum_real + sum_imag * I;
}*/

double complex
dtft_fractor_sum(double freq, const fftwf_complex* decoded_signal, const double* full_times, int signal_len) {
    if (signal_len <= 0) {
        return 0.0 + 0.0 * I;
    }

    const double omega = -2.0 * M_PI * freq;

    double sum_real = 0.0;
    double sum_imag = 0.0;

    // Initial rotation
    double theta = omega * full_times[0];
    double pr = cos(theta);
    double pi = sin(theta);

    // Default sampling interval
    const double dt = full_times[1] - full_times[0];

    const double step_theta = omega * dt;
    const double qr = cos(step_theta);
    const double qi = sin(step_theta);

    for (int n = 0; n < signal_len; n++) {
        // Accumulate DTFT
        const double xr = crealf(decoded_signal[n]);
        const double xi = cimagf(decoded_signal[n]);

        sum_real += pr * xr - pi * xi;
        sum_imag += pr * xi + pi * xr;

        if (n == signal_len - 1) {
            break;
        }

        const double actual_dt = full_times[n + 1] - full_times[n];

        if (fabs(actual_dt - dt) > 1e-12) {
            // Irregular step: calculate exact rotation
            theta = omega * full_times[n + 1];

            pr = cos(theta);
            pi = sin(theta);

        } else {
            // Regular step: recursive rotation
            const double next_pr = pr * qr - pi * qi;
            const double next_pi = pr * qi + pi * qr;

            pr = next_pr;
            pi = next_pi;
        }

        // Correct numerical drift
        if ((n & 127) == 127) {
            const double norm = hypot(pr, pi);
            pr /= norm;
            pi /= norm;
        }
    }

    return sum_real + sum_imag * I;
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

// ------- Doppler + Acceleration -------

double complex dtft_accel_fractor_sum(
    double freq,
    double accel,
    const fftwf_complex* decoded_signal,
    const double* full_times,
    int signal_len
) {
    double complex sum = 0.0 + 0.0 * I;
    const double minus_two_pi_f = -2.0 * M_PI * freq;
    const double minus_pi_a = -M_PI * accel;

    for (int n = 0; n < signal_len; n++) {
        double t = full_times[n];
        double theta = (minus_two_pi_f * t) + (minus_pi_a * t * t);
        double complex factor = cos(theta) + sin(theta) * I;
        sum += factor * (double complex)(decoded_signal[n]);
    }
    return sum;
}

double dtft_accel_optimize_fun(
    double freq,
    double accel,
    const fftwf_complex* decoded_signal,
    const double* full_times,
    int signal_len
) {
    double complex fractor_sum = dtft_accel_fractor_sum(freq, accel, decoded_signal, full_times, signal_len);

    double real = creal(fractor_sum);
    double imag = cimag(fractor_sum);
    double mag = (real * real) + (imag * imag);

    return -mag;
}

static double dtft_accel_optimize_wrapper(const double x[2], void* params) {
    dtft_params* ctx = (dtft_params*)params;

    return dtft_accel_optimize_fun(x[0], x[1], ctx->decoded_signal, ctx->full_times, ctx->signal_len);
}

void dtft_solve_with_acceleration(
    const fftwf_complex* decoded_signal,
    const double* full_times,
    int signal_len,
    double start_freq,
    double start_accel,
    double freq_start,
    double freq_end,
    double accel_start,
    double accel_end,
    double* fmin_pwr,
    double* freq_est,
    double* accel_est,
    double* phi
) {
    dtft_params params = {.decoded_signal = decoded_signal, .full_times = full_times, .signal_len = signal_len};

    const double start_x[2] = {start_freq, start_accel};
    const double lower_bounds[2] = {freq_start, accel_start};
    const double upper_bounds[2] = {freq_end, accel_end};
    double xmin[2] = {0.0, 0.0};

    double value =
        minimize_nelder_mead_2d(start_x, lower_bounds, upper_bounds, &dtft_accel_optimize_wrapper, &params, xmin);

    *freq_est = xmin[0];
    *accel_est = xmin[1];
    *fmin_pwr = -value;

    double complex fractor_sum = dtft_accel_fractor_sum(xmin[0], xmin[1], decoded_signal, full_times, signal_len);
    *phi = atan2(cimag(fractor_sum), creal(fractor_sum));
}
