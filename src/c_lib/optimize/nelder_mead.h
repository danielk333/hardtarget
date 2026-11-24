double minimize_nelder_mead_2d(
    const double start_x[2],
    const double lower_bounds[2],
    const double upper_bounds[2],
    double (*f)(const double x[2], void*),
    void* params,
    double xmin[2]
);
