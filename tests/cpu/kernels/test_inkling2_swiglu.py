"""The fused softcap retains signed activations where CUDA tanh flushes them."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "INKLING2_SWIGLU_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import numpy as np
import torch
import triton.language as tl
from triton.runtime.interpreter import interpreter_builder
from transformers.models.inkling2 import modeling_inkling2 as m
from halo.kernels import fused_glu

# The CPU interpreter has no libdevice. Simulate tanh flushing just its subnormal inputs.
def tanh(arg):
    values = interpreter_builder.unary_op(
        arg.handle, lambda x: np.where(abs(x) < np.finfo(np.float32).tiny, np.copysign(0, x), np.tanh(x))
    )
    return tl.tensor(values, arg.type)

def exp(arg):
    return tl.tensor(interpreter_builder.unary_op(arg.handle, np.exp), arg.type)

fused_glu.tanh = tanh
fused_glu.exp = exp
tiny = torch.finfo(torch.float32).tiny
gate = torch.tensor([[tiny, -tiny, tiny, -tiny]])
up = torch.tensor([[0.5, 0.5, -0.5, -0.5]])
config = m.Inkling2TextConfig(mlp_gate_softcap=4.0, mlp_up_softcap=25.0)
expected = m.Inkling2SoftcappedSwiGLU(config)(gate, up)
actual = fused_glu.fused_inkling2_swiglu(gate, up, 4.0, 25.0)
findings = []
if not torch.equal(expected.view(torch.int32), actual.view(torch.int32)):
    findings.append(f"expected {{expected.tolist()}}, got {{actual.tolist()}}")
print({_MARKER!r} + "|".join(findings))
"""


def test_softcapped_swiglu_retains_signed_subnormals():
    findings = probe_findings(_PROBE, _MARKER)
    assert not findings, "\n".join(findings)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
