from pathlib import Path

import numpy as np
import pyopencl as cl

from common import EPSILON, MAX_ITER, A, matrix_type

KERNELS = Path(__file__).with_name("kernels.cl").read_text()

class GpuContext:
    def __init__(self) -> None:
        device = cl.get_platforms()[0].get_devices(cl.device_type.GPU)[0]
        self.ctx = cl.Context([device])
        self.queue = cl.CommandQueue(self.ctx)
        program = cl.Program(self.ctx, KERNELS).build()
        self.multiply = cl.Kernel(program, "multiply")
        self.newton_step = cl.Kernel(program, "newton_step")
        self.row_diff_squares = cl.Kernel(program, "row_diff_squares")
        self.row_squares = cl.Kernel(program, "row_squares")
        self.first_approximation = cl.Kernel(program, "first_approximation")


_gpu: GpuContext | None = None


def get_gpu() -> GpuContext:
    global _gpu
    if _gpu is None:
        _gpu = GpuContext()
    return _gpu

def calculate_reverse_matrix(matrix: matrix_type) -> matrix_type:
    gpu = get_gpu()
    ctx, queue = gpu.ctx, gpu.queue
    mf = cl.mem_flags

    # data prep
    a = np.array(matrix, dtype=np.float64)
    n = a.shape[0]
    n_arg = np.int32(n)

    # GPU memory allocation
    a_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
    b_buf = cl.Buffer(ctx, mf.READ_WRITE, a.nbytes)
    next_buf = cl.Buffer(ctx, mf.READ_WRITE, a.nbytes)
    ba_buf = cl.Buffer(ctx, mf.READ_WRITE, a.nbytes)
    bab_buf = cl.Buffer(ctx, mf.READ_WRITE, a.nbytes)
    sums_buf = cl.Buffer(ctx, mf.WRITE_ONLY, n * a.itemsize)
    row_sums = np.empty(n, dtype=np.float64)

    # B0 = A^T / tr(A^T * A)
    gpu.row_squares(queue, (n,), None, a_buf, sums_buf, n_arg)
    cl.enqueue_copy(queue, row_sums, sums_buf)
    trace = sum(row_sums.tolist())
    gpu.first_approximation(queue, (n, n), None, a_buf, b_buf,
                            np.float64(trace), n_arg)

    # gpu iteration
    for _ in range(MAX_ITER):
        gpu.multiply(queue, (n, n), None, b_buf, a_buf, ba_buf, n_arg)
        gpu.multiply(queue, (n, n), None, ba_buf, b_buf, bab_buf, n_arg)
        gpu.newton_step(queue, (n * n,), None, b_buf, bab_buf, next_buf)
        gpu.row_diff_squares(queue, (n,), None, next_buf, b_buf, sums_buf, n_arg)

        cl.enqueue_copy(queue, row_sums, sums_buf)   # waits for the GPU
        b_buf, next_buf = next_buf, b_buf

        if sum(row_sums.tolist()) ** 0.5 < EPSILON:
            break

    # save
    result = np.empty_like(a)
    cl.enqueue_copy(queue, result, b_buf)
    return result.tolist()


if __name__ == "__main__":
    for row in calculate_reverse_matrix(A):
        print(row)