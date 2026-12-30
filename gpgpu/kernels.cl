__kernel void multiply(__global const double *a, __global const double *b,
                       __global double *c, const int n)
{
    const int i = get_global_id(0);
    const int j = get_global_id(1);
    double sum = 0.0;
    for (int k = 0; k < n; k++)
        sum += a[i * n + k] * b[k * n + j];
    c[i * n + j] = sum;
}

// b_next = 2 * b - bab
__kernel void newton_step(__global const double *b, __global const double *bab,
                          __global double *b_next)
{
    const int i = get_global_id(0);
    b_next[i] = 2.0 * b[i] - bab[i];
}

// one work-item sums (x - y)^2 over one row
__kernel void row_diff_squares(__global const double *x, __global const double *y,
                               __global double *row_sums, const int n)
{
    const int i = get_global_id(0);
    double sum = 0.0;
    for (int j = 0; j < n; j++) {
        const double d = x[i * n + j] - y[i * n + j];
        sum += d * d;
    }
    row_sums[i] = sum;
}