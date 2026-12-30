from pathlib import Path

import numpy as np
import pyopencl as cl

from common import EPSILON, MAX_ITER, A, matrix_type

KERNELS = Path(__file__).with_name("kernels.cl").read_text()