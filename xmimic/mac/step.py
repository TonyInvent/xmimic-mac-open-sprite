"""Lower the upstream packed step and its reverse sweep to MLX Metal kernels."""

import re
import runpy
from types import SimpleNamespace

import mlx.core as mx

from tools import gen_step_kernel


def _kernel(name, body, group, inputs, outputs):
    # gen_step_kernel's default layout uses a 1D grid of 32-wide SIMD groups.
    body = body.split("{", 1)[1].rsplit("}", 1)[0]
    body = body.replace("blockIdx.x", "int(threadgroup_position_in_grid.x)")
    body = body.replace("threadIdx.x", "int(thread_index_in_threadgroup)")
    body = body.replace("blockDim.x", str(group)).replace("__shared__", "threadgroup")
    body = body.replace("__syncthreads()", "threadgroup_barrier(mem_flags::mem_threadgroup)")
    body = re.sub(r"(const )?float\* ([pq]\w+) =", r"auto \2 =", body)
    body = re.sub(r"\b(sin|cos|sqrt)f\(", r"metal::\1(", body)
    source = "const int B = X_shape[0];\n" + body
    kernel = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=list(outputs), source=source)

    def launch(*args):
        b = args[0].shape[0]
        core = 6 * ((b + 63) // 64) if name == "xm_fwd" else (b + 31) // 32
        groups = core + (b * 32 + group - 1) // group
        return tuple(kernel(inputs=args, grid=(groups * group, 1, 1), threadgroup=(group, 1, 1),
                            output_shapes=[(b, n) for n in outputs.values()],
                            output_dtypes=[mx.float32] * len(outputs)))

    return launch


def make_step(joints=29, substeps=4):
    if (joints, substeps) not in ((29, 4), (31, 10)):
        raise ValueError("Unsupported Metal step layout")
    gen = SimpleNamespace(**runpy.run_path(gen_step_kernel.__file__, init_globals={"STEP_SHAPE": (joints, substeps)}))
    source, _, stats = gen.c_text()
    if stats["cfg"] != "F6B5-t64":
        raise ValueError("Unset XM_STEP_CFG to use the Metal layout")
    _, f, b = source.split('extern "C" __global__ void ')
    forward = _kernel("xm_fwd", f, 64, "X Y A RR NZ DQ0 C".split(), dict(X1=gen.NX, O=gen.NO, FT=gen.NF))
    reverse = _kernel("xm_bwd", b, 160, "X Y RR C GX1 GO GFT".split(), dict(GX=gen.NX, GY=gen.NY, GA=gen.J))

    @mx.custom_function
    def step(x, y, a, rr, nz, dq, c):
        return forward(x, y, a, rr, nz, dq, c)

    @step.vjp
    def backward(primals, cotangents, outputs):
        x, y, _, rr, nz, dq, c = primals
        grad = reverse(x, y, rr, c, *cotangents)
        return (*grad, *(mx.zeros_like(v) for v in (rr, nz, dq, c)))

    return step
