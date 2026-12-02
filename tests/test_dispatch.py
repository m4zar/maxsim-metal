"""Check dispatch decisions without needing an Apple GPU."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def adapter():
    path = Path(__file__).resolve().parents[1] / "torch-ext/maxsim_metal/layers.py"
    spec = importlib.util.spec_from_file_location("maxsim_dispatch_probe.layers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MpsInput:
    def __init__(self, tensor, device="mps"):
        self.tensor = tensor
        self.device = torch.device(device)
        self.dtype = tensor.dtype
        self.requires_grad = tensor.requires_grad

    def numel(self):
        return self.tensor.numel()

    def to(self, dtype):
        return self.tensor.to(dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("pairwise", [False, True])
def test_dispatch_values_and_gradients(adapter, monkeypatch, dtype, pairwise):
    monkeypatch.setattr(adapter, "_has_metal", lambda: True)
    calls = []

    def score(a, b, q_mask, d_mask, pairwise):
        assert a.dtype == b.dtype == dtype
        calls.append(True)
        return adapter._reference(a.to(torch.float16).float(), b.to(torch.float16).float(), q_mask, d_mask, pairwise)

    monkeypatch.setitem(sys.modules, "maxsim_dispatch_probe._metal", SimpleNamespace(maxsim=score))
    torch.manual_seed(42)
    a = torch.randn(2, 3, 16, dtype=dtype, requires_grad=True)
    b = torch.randn(2, 5, 16, dtype=dtype, requires_grad=True)
    am = torch.tensor([[True, False, True], [True, True, True]])
    bm = torch.ones(2, 5, dtype=torch.bool)
    bm[0, -1] = False
    operation = adapter.MaxSimPairwise() if pairwise else adapter.MaxSim()
    observed = operation(MpsInput(a), MpsInput(b), am, bm)
    expected = adapter._reference(a.half().float(), b.half().float(), am, bm, pairwise)
    torch.testing.assert_close(observed, expected)
    actual_gradients = torch.autograd.grad(observed.sum(), (a, b))
    expected_gradients = torch.autograd.grad(expected.sum(), (a, b))
    for actual, expected in zip(actual_gradients, expected_gradients):
        assert torch.isfinite(actual).all() and actual.abs().sum() > 0
        torch.testing.assert_close(actual, expected)
    assert calls == [True]


@pytest.mark.parametrize("layer", ["MaxSim", "MaxSimPairwise"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_other_devices_use_the_reference(adapter, monkeypatch, device, layer):
    gate = Mock(return_value=True)
    monkeypatch.setattr(adapter, "_has_metal", gate)
    monkeypatch.setitem(sys.modules, "maxsim_dispatch_probe._metal", SimpleNamespace(maxsim=lambda *args: "fused"))
    monkeypatch.setattr(adapter, "_reference", lambda *args: "reference")
    a, b = torch.randn(2, 3, 16), torch.randn(2, 5, 16)
    assert getattr(adapter, layer)()(MpsInput(a, device), MpsInput(b, device), None, None) == "reference"
    assert not gate.called


@pytest.mark.parametrize(
    "has_metal, compiling, deterministic, warn_only, b_grad, grad_enabled, path",
    [
        (False, False, False, False, True, True, "reference"),
        (True, True, False, False, True, True, "reference"),
        (True, False, True, False, True, True, "reference"),
        (True, False, True, False, False, True, "fused"),
        (True, False, True, False, True, False, "fused"),
        (True, False, True, True, True, True, "fused"),
    ],
)
def test_dispatch_metal_fallbacks(
    adapter, monkeypatch, has_metal, compiling, deterministic, warn_only, b_grad, grad_enabled, path
):
    gate = Mock(return_value=has_metal)
    monkeypatch.setattr(adapter, "_has_metal", gate)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: deterministic)
    monkeypatch.setattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: warn_only)
    monkeypatch.setattr(adapter, "_reference", lambda *args: "reference")
    monkeypatch.setitem(sys.modules, "maxsim_dispatch_probe._metal", SimpleNamespace(maxsim=lambda *args: "fused"))
    a, b = torch.randn(2, 3, 16, requires_grad=True), torch.randn(2, 5, 16, requires_grad=b_grad)
    with torch.set_grad_enabled(grad_enabled):
        assert adapter.MaxSim()(MpsInput(a, "mps"), MpsInput(b, "mps"), None, None) == path
    assert not (compiling and gate.called), "torch.compile cannot trace the Metal gate"


@pytest.mark.parametrize("case", ["fused", "float64", "mixed dtypes", "no queries", "no documents", "float query mask"])
def test_dispatch_input_fallbacks(adapter, monkeypatch, case):
    monkeypatch.setattr(adapter, "_has_metal", lambda: True)
    monkeypatch.setattr(adapter, "_reference", lambda *args: "reference")
    monkeypatch.setitem(sys.modules, "maxsim_dispatch_probe._metal", SimpleNamespace(maxsim=lambda *args: "fused"))
    a, b, a_mask = torch.randn(2, 3, 16), torch.randn(2, 5, 16), None
    if case == "float64":
        a, b = a.double(), b.double()
    elif case == "mixed dtypes":
        b = b.half()
    elif case == "no queries":
        a = a[:0]
    elif case == "no documents":
        b = b[:0]
    elif case == "float query mask":
        a_mask = torch.ones(2, 3)
    assert adapter.MaxSim()(MpsInput(a), MpsInput(b), a_mask, None) == ("fused" if case == "fused" else "reference")


@pytest.mark.parametrize("layer", ["MaxSim", "MaxSimPairwise"])
def test_layers_declare_backward_and_no_compile(adapter, layer):
    assert getattr(adapter, layer).has_backward is True
    assert getattr(adapter, layer).can_torch_compile is False


@pytest.mark.parametrize(
    "available, name, error, expected",
    [
        (True, "Apple M4 Pro", None, True),
        (True, "Apple M5 Max", SyntaxError, False),
        (True, "Apple M5 Max", RuntimeError, False),
        (True, "Intel Radeon", None, False),
        (False, "Apple M5 Max", None, False),
    ],
)
def test_metal_gate(adapter, monkeypatch, available, name, error, expected):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: available)
    monkeypatch.setattr(torch.backends.mps, "get_name", lambda: name, raising=False)
    monkeypatch.setitem(sys.modules, "maxsim_dispatch_probe._metal", SimpleNamespace(_library=Mock(side_effect=error)))
    assert adapter._has_metal() is expected


def test_metal_layout_checks():
    path = Path(__file__).parents[1] / "torch-ext/maxsim_metal/_metal.py"
    spec = importlib.util.spec_from_file_location("maxsim_dispatch_probe_metal", path)
    metal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metal)
    lane, i = torch.arange(32)[:, None], torch.arange(16)
    col, row = ((lane >> 2 & 2) | (lane & 1)) * 4, (lane >> 2 & 4) | (lane >> 1 & 3)  # the layout of an M5
    a, b = (col + i[:8] % 4, row + i[:8] // 4 * 8), (col + i % 4, row + i // 4 * 8)
    c = (col + i % 4 + i // 8 * 16, row + i // 4 % 2 * 8)
    coords = torch.cat([torch.stack(torch.broadcast_tensors(*t), -1) for t in (a, b, c)], 1)
    assert "#define ROW_LANES 9" in metal._defines(coords)
    for dst, src in [
        (([1, 2], slice(24, 40)), ([2, 1], slice(24, 40))),  # rows of C on lanes that differ in more than fixed bits
        ((1, slice(8)), (0, slice(8))),  # a cell of A held twice
        ((0, [8, 9]), (0, [9, 8])),  # offsets of B that differ between lanes
    ]:
        broken = coords.clone()
        broken[dst] = coords[src]
        with pytest.raises(RuntimeError):
            metal._defines(broken)
