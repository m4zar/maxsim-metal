"""Check that inside Sentence Transformers the fallback is the original scoring, exactly, values and gradients."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from kernels import LocalLayerRepository, Mode, kernelize, use_kernel_mapping

colbert = pytest.importorskip(
    "sentence_transformers.multi_vector_encoder.scoring.colbert",
    reason="needs the Sentence Transformers MaxSim kernel integration",
)
similarity = pytest.importorskip(
    "sentence_transformers.util.similarity",
    reason="needs the Sentence Transformers MaxSim kernel integration",
)

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "build" / "torch-metal" / "metadata.json").exists(),
    reason="needs the build directory, present on the kernel repository's v0 branch",
)


@pytest.fixture
def layers(monkeypatch):
    from kernels import get_local_kernel

    kernel = get_local_kernel(ROOT)
    monkeypatch.setattr(kernel.layers, "_has_metal", lambda: False)
    return kernel.layers


def kernelized(layers, pairwise, device):
    original, name, layer = (
        (colbert._MaxSimPairwise, "STMaxSimPairwise", layers.MaxSimPairwise)
        if pairwise
        else (colbert._MaxSim, "STMaxSim", layers.MaxSim)
    )
    operation = original()
    mapping = {name: {device: LocalLayerRepository(ROOT, layer_name=layer.__name__)}}
    with use_kernel_mapping(mapping, inherit_mapping=False):
        kernelize(operation, mode=Mode.INFERENCE, device=device)
    assert operation.forward.__func__ is layer.forward
    return operation


DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("pairwise", [False, True])
@pytest.mark.parametrize("grad", [False, True])
def test_fallback_matches_original_scoring(layers, monkeypatch, device, dtype, masked, pairwise, grad):
    function = "_maxsim_score_pairs" if pairwise else "_maxsim_score_documents"
    reference = getattr(similarity, function)
    spy = Mock(wraps=reference)
    monkeypatch.setattr(colbert, function, spy)
    operation = kernelized(layers, pairwise, device)
    torch.manual_seed(0)
    a = torch.randn(3, 5, 16, device=device, dtype=dtype).requires_grad_(grad)
    b = torch.randn(3, 7, 16, device=device, dtype=dtype).requires_grad_(grad)
    a_mask = b_mask = None
    if masked:
        a_mask = torch.rand(3, 5, device=device) > 0.3
        b_mask = torch.rand(3, 7, device=device) > 0.3
        b_mask[1] = False  # a document without any token
    expected = reference(a, b, a_mask, b_mask)
    observed = operation(a, b, a_mask, b_mask)
    spy.assert_called_once()
    assert torch.equal(observed, expected)
    if grad:
        weights = torch.randn_like(observed)
        for actual, target in zip(
            torch.autograd.grad(observed, (a, b), weights), torch.autograd.grad(expected, (a, b), weights), strict=True
        ):
            assert torch.equal(actual, target)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pairwise", [False, True])
@pytest.mark.parametrize("grad", [False, True])
def test_zero_width_documents_match_original_scoring(layers, device, pairwise, grad):
    reference = similarity._maxsim_score_pairs if pairwise else similarity._maxsim_score_documents
    operation = kernelized(layers, pairwise, device)
    a = torch.randn(3, 4, 16, device=device).requires_grad_(grad)
    b = torch.randn(3, 0, 16, device=device).requires_grad_(grad)
    expected, observed = reference(a, b, None, None), operation(a, b, None, None)
    assert torch.equal(observed, expected)
    assert observed.requires_grad == expected.requires_grad
