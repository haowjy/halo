"""Block attention's query count and sequence length select independent kernel paths."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "INKLING2_RESIDUAL_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import inkling2_residual as residual

torch.set_num_threads(1)
torch.manual_seed(747)
findings = []
for tokens in (1, 7):
    for queries in (1, 3, 4):
        # The non-packed block stride occurs when Mini slices the previous pass's states.
        blocks = torch.randn(1, tokens, 4, 37)[..., 1:, :].requires_grad_()
        partial = torch.randn(1, tokens, 37, requires_grad=True)
        query = torch.randn(queries, 37, requires_grad=True)
        inputs = blocks, partial, query
        expected = residual.block_attention_residual_eager(*inputs, 1e-6)
        actual = residual._BlockAttentionResidual.apply(*inputs, 1e-6, True)
        grad_out = torch.randn_like(expected)
        want_grads = torch.autograd.grad(expected, inputs, grad_out)
        got_grads = torch.autograd.grad(actual, inputs, grad_out)
        try:
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
            for actual_grad, expected_grad in zip(got_grads, want_grads, strict=True):
                torch.testing.assert_close(actual_grad, expected_grad, atol=2e-5, rtol=2e-5)
        except AssertionError as exc:
            findings.append(f"T={{tokens}}, Q={{queries}}: {{exc}}")
print({_MARKER!r} + "|".join(findings))
"""


def test_residual_matches_eager_across_token_lengths_and_query_counts():
    findings = probe_findings(_PROBE, _MARKER)
    assert not findings, "\n".join(findings)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
