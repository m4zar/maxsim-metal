"""Check that inside Sentence Transformers the fallback scores exactly like the original, values and gradients."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import kernels.layer.layer as layer_library
import pytest
import torch
from kernels import LayerRepository, Mode, kernelize, use_kernel_mapping

colbert = pytest.importorskip("sentence_transformers.multi_vector_encoder.scoring.colbert")
similarity = pytest.importorskip("sentence_transformers.util.similarity")

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


@pytest.fixture
def layers(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "torch-ext/maxsim_metal/layers.py"
    spec = importlib.util.spec_from_file_location("maxsim_fallback_probe.layers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_has_metal", lambda: False)
    monkeypatch.setattr(layer_library, "get_kernel", lambda *args, **kwargs: SimpleNamespace(layers=module))
    monkeypatch.setattr(layer_library, "_CACHED_LAYER", {})
    return module


def kernelized(layers, pairwise, device):
    original, name, layer = (
        (colbert._MaxSimPairwise, "STMaxSimPairwise", layers.MaxSimPairwise)
        if pairwise
        else (colbert._MaxSim, "STMaxSim", layers.MaxSim)
    )
    operation = original()
    mapping = {name: {device: LayerRepository("test/maxsim", layer_name=layer.__name__, revision="test")}}
    with use_kernel_mapping(mapping, inherit_mapping=False):
        kernelize(operation, mode=Mode.INFERENCE, device=device)
    assert operation.forward.__func__ is layer.forward
    return operation


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("pairwise", [False, True])
@pytest.mark.parametrize("grad", [False, True])
def test_fallback_matches_original_scoring(layers, monkeypatch, device, dtype, masked, pairwise, grad):
    function = "_maxsim_score_pairs" if pairwise else "_maxsim_score_documents"
    reference = getattr(similarity, function)
    spy, logger = Mock(wraps=reference), Mock()
    monkeypatch.setattr(colbert, function, spy)
    monkeypatch.setattr(similarity, "logger", logger)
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
    warnings = logger.warning_once.call_count
    logger.reset_mock()
    weights = torch.randn_like(expected)
    expected_gradients = torch.autograd.grad(expected, (a, b), weights) if grad else ()
    if grad:
        monkeypatch.setattr(torch.Tensor, "masked_fill_", Mock(side_effect=AssertionError("filled in place")))
    observed = operation(a, b, a_mask, b_mask)
    assert torch.equal(observed, expected)
    assert logger.warning_once.call_count == warnings
    assert spy.called != grad
    gradients = torch.autograd.grad(observed, (a, b), weights) if grad else ()
    for actual, target in zip(gradients, expected_gradients, strict=True):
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


@pytest.mark.parametrize(
    "grad_enabled, queries_need_grad, documents_need_grad, original",
    [(False, True, True, True), (True, False, False, True), (True, True, False, False), (True, False, True, False)],
)
def test_original_scoring_runs_unless_gradients_are_needed(
    layers, monkeypatch, grad_enabled, queries_need_grad, documents_need_grad, original
):
    spy = Mock(wraps=similarity._maxsim_score_documents)
    monkeypatch.setattr(colbert, "_maxsim_score_documents", spy)
    operation = kernelized(layers, False, "cpu")
    a = torch.randn(3, 5, 16).requires_grad_(queries_need_grad)
    b = torch.randn(3, 7, 16).requires_grad_(documents_need_grad)
    with torch.set_grad_enabled(grad_enabled):
        operation(a, b, None, None)
    assert spy.called == original
