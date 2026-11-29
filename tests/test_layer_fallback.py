"""Check that the fallback inside Sentence Transformers is the original scoring, exactly."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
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
    root = Path(__file__).resolve().parents[1] / "torch-ext/maxsim_metal"
    package = ModuleType("_maxsim_fallback_tests")
    package.__path__ = [str(root)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    spec = importlib.util.spec_from_file_location(package.__name__ + ".layers", root / "layers.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_has_metal", lambda: False)
    monkeypatch.setattr(layer_library, "get_kernel", lambda *args, **kwargs: SimpleNamespace(layers=module))
    monkeypatch.setattr(layer_library.LayerRepository, "_resolve_revision", lambda self: "test")
    monkeypatch.setattr(layer_library, "_CACHED_LAYER", {})
    return module


def kernelized(original, name, layer_name, device):
    operation = original()
    mapping = {name: {device: LayerRepository("test/maxsim", layer_name=layer_name, version=0)}}
    with use_kernel_mapping(mapping, inherit_mapping=False):
        kernelize(operation, mode=Mode.INFERENCE, device=device)
    return operation


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("pairwise", [False, True])
def test_fallback_matches_original_scoring(layers, monkeypatch, device, dtype, masked, pairwise):
    original, name, function = (
        (colbert._MaxSimPairwise, "STMaxSimPairwise", "_maxsim_score_pairs")
        if pairwise
        else (colbert._MaxSim, "STMaxSim", "_maxsim_score_documents")
    )
    reference = getattr(similarity, function)
    spy = Mock(wraps=reference)
    monkeypatch.setattr(colbert, function, spy)
    operation = kernelized(original, name, "MaxSimPairwise" if pairwise else "MaxSim", device)
    torch.manual_seed(0)
    a = torch.randn(3, 5, 16, device=device, dtype=dtype).requires_grad_()
    b = torch.randn(3, 7, 16, device=device, dtype=dtype).requires_grad_()
    a_mask = b_mask = None
    if masked:
        a_mask = torch.rand(3, 5, device=device) > 0.3
        b_mask = torch.rand(3, 7, device=device) > 0.3
        b_mask[1] = False  # a document without any token
    expected = reference(a, b, a_mask, b_mask)
    observed = operation(a, b, a_mask, b_mask)
    spy.assert_called_once()
    assert torch.equal(observed, expected)
    weights = torch.randn_like(observed)
    for actual, target in zip(
        torch.autograd.grad(observed, (a, b), weights), torch.autograd.grad(expected, (a, b), weights)
    ):
        assert torch.equal(actual, target)


@pytest.mark.parametrize("device", DEVICES)
def test_zero_width_documents_match_original_scoring(layers, device):
    operation = kernelized(colbert._MaxSim, "STMaxSim", "MaxSim", device)
    a, b = torch.randn(2, 4, 16, device=device), torch.randn(3, 0, 16, device=device)
    assert torch.equal(operation(a, b, None, None), similarity._maxsim_score_documents(a, b, None, None))
