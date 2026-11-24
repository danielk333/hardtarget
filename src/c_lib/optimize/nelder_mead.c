#include "nelder_mead.h"

#include <math.h>

// Nelder-Mead standard constants (matching SciPy defaults)
#define NM_ITMAX 400      // SciPy default maxiter for N=2 is 200 * N = 400
#define NM_XATOL 1.0e-4   // SciPy default xatol
#define NM_FATOL 1.0e-4   // SciPy default fatol
#define NM_NONZDELT 0.05  // Non-zero initial simplex step
#define NM_ZDELT 0.00025  // Zero initial simplex step

#define NM_RHO 1.0    // Reflection
#define NM_CHI 2.0    // Expansion
#define NM_PSI 0.5    // Contraction
#define NM_SIGMA 0.5  // Shrink

static inline double clamp_val(double val, double low, double high) {
    if (val < low) return low;
    if (val > high) return high;
    return val;
}

static inline void clamp_point_2d(double p[2], const double lower[2], const double upper[2]) {
    p[0] = clamp_val(p[0], lower[0], upper[0]);
    p[1] = clamp_val(p[1], lower[1], upper[1]);
}

double minimize_nelder_mead_2d(
    const double start_x[2],
    const double lower_bounds[2],
    const double upper_bounds[2],
    double (*f)(const double x[2], void*),
    void* params,
    double xmin[2]
) {
    double sim[3][2];
    double fsim[3];

    // Initialize vertex 0
    sim[0][0] = start_x[0];
    sim[0][1] = start_x[1];
    clamp_point_2d(sim[0], lower_bounds, upper_bounds);
    fsim[0] = (*f)(sim[0], params);

    // Initialize vertices 1 and 2 (SciPy simplex initialization)
    for (int k = 0; k < 2; k++) {
        sim[k + 1][0] = sim[0][0];
        sim[k + 1][1] = sim[0][1];

        double y = sim[0][k];
        if (y != 0.0) {
            sim[k + 1][k] = (1.0 + NM_NONZDELT) * y;
        } else {
            sim[k + 1][k] = NM_ZDELT;
        }

        // Reflect into bounds if initial step exceeds upper bound (matches SciPy)
        if (sim[k + 1][k] > upper_bounds[k]) {
            sim[k + 1][k] = 2.0 * upper_bounds[k] - sim[k + 1][k];
        }
        clamp_point_2d(sim[k + 1], lower_bounds, upper_bounds);
        fsim[k + 1] = (*f)(sim[k + 1], params);
    }

    for (int iter = 0; iter < NM_ITMAX; iter++) {
        // Sort simplex vertices so fsim[0] <= fsim[1] <= fsim[2]
        for (int i = 0; i < 2; i++) {
            for (int j = i + 1; j < 3; j++) {
                if (fsim[j] < fsim[i]) {
                    double tmp_f = fsim[i];
                    fsim[i] = fsim[j];
                    fsim[j] = tmp_f;

                    double tmp_x0 = sim[i][0];
                    double tmp_x1 = sim[i][1];
                    sim[i][0] = sim[j][0];
                    sim[i][1] = sim[j][1];
                    sim[j][0] = tmp_x0;
                    sim[j][1] = tmp_x1;
                }
            }
        }

        // Check convergence (max coordinate diff <= xatol && max f diff <= fatol)
        double max_xdiff = 0.0;
        double max_fdiff = 0.0;
        for (int i = 1; i < 3; i++) {
            double dx0 = fabs(sim[i][0] - sim[0][0]);
            double dx1 = fabs(sim[i][1] - sim[0][1]);
            if (dx0 > max_xdiff) max_xdiff = dx0;
            if (dx1 > max_xdiff) max_xdiff = dx1;

            double df = fabs(fsim[i] - fsim[0]);
            if (df > max_fdiff) max_fdiff = df;
        }
        if (max_xdiff <= NM_XATOL && max_fdiff <= NM_FATOL) {
            break;
        }

        // Centroid of best 2 vertices (0 and 1)
        double xbar[2] = {0.5 * (sim[0][0] + sim[1][0]), 0.5 * (sim[0][1] + sim[1][1])};

        // Reflection
        double xr[2] = {(1.0 + NM_RHO) * xbar[0] - NM_RHO * sim[2][0], (1.0 + NM_RHO) * xbar[1] - NM_RHO * sim[2][1]};
        clamp_point_2d(xr, lower_bounds, upper_bounds);
        double fxr = (*f)(xr, params);

        int do_shrink = 0;

        if (fxr < fsim[0]) {
            // Expansion
            double xe[2] = {
                (1.0 + NM_RHO * NM_CHI) * xbar[0] - NM_RHO * NM_CHI * sim[2][0],
                (1.0 + NM_RHO * NM_CHI) * xbar[1] - NM_RHO * NM_CHI * sim[2][1]
            };
            clamp_point_2d(xe, lower_bounds, upper_bounds);
            double fxe = (*f)(xe, params);

            if (fxe < fxr) {
                sim[2][0] = xe[0];
                sim[2][1] = xe[1];
                fsim[2] = fxe;
            } else {
                sim[2][0] = xr[0];
                sim[2][1] = xr[1];
                fsim[2] = fxr;
            }
        } else {
            if (fxr < fsim[1]) {
                sim[2][0] = xr[0];
                sim[2][1] = xr[1];
                fsim[2] = fxr;
            } else {
                // Contraction
                if (fxr < fsim[2]) {
                    // Outside contraction
                    double xc[2] = {
                        (1.0 + NM_PSI * NM_RHO) * xbar[0] - NM_PSI * NM_RHO * sim[2][0],
                        (1.0 + NM_PSI * NM_RHO) * xbar[1] - NM_PSI * NM_RHO * sim[2][1]
                    };
                    clamp_point_2d(xc, lower_bounds, upper_bounds);
                    double fxc = (*f)(xc, params);

                    if (fxc <= fxr) {
                        sim[2][0] = xc[0];
                        sim[2][1] = xc[1];
                        fsim[2] = fxc;
                    } else {
                        do_shrink = 1;
                    }
                } else {
                    // Inside contraction
                    double xcc[2] = {
                        (1.0 - NM_PSI) * xbar[0] + NM_PSI * sim[2][0], (1.0 - NM_PSI) * xbar[1] + NM_PSI * sim[2][1]
                    };
                    clamp_point_2d(xcc, lower_bounds, upper_bounds);
                    double fxcc = (*f)(xcc, params);

                    if (fxcc < fsim[2]) {
                        sim[2][0] = xcc[0];
                        sim[2][1] = xcc[1];
                        fsim[2] = fxcc;
                    } else {
                        do_shrink = 1;
                    }
                }
            }
        }

        if (do_shrink) {
            for (int j = 1; j < 3; j++) {
                sim[j][0] = sim[0][0] + NM_SIGMA * (sim[j][0] - sim[0][0]);
                sim[j][1] = sim[0][1] + NM_SIGMA * (sim[j][1] - sim[0][1]);
                clamp_point_2d(sim[j], lower_bounds, upper_bounds);
                fsim[j] = (*f)(sim[j], params);
            }
        }
    }

    // Find best vertex before returning
    int best = 0;
    for (int i = 1; i < 3; i++) {
        if (fsim[i] < fsim[best]) {
            best = i;
        }
    }

    xmin[0] = sim[best][0];
    xmin[1] = sim[best][1];
    return fsim[best];
}
