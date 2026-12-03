"""Check the native provider without requiring Sentence Transformers."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from kernels import get_local_kernel


@pytest.fixture(scope="module")
def kernel():
    return get_local_kernel(Path(__file__).resolve().parents[1])


DEVICES = [
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is required"))
]


def fused(kernel):
    if not kernel.layers._has_metal():
        pytest.skip("The fused provider is not available")
    return kernel._private_for_testing


def relative_error(actual, target):
    return ((actual.float() - target.float()).norm() / target.float().norm().clamp_min(1e-9)).item()


def reference(a, b, am, bm, pairwise):
    values = torch.einsum("bsh,bth->bst" if pairwise else "ash,bth->abst", a, b)
    if bm is not None:
        valid = bm[:, None, :] if pairwise else bm[None, :, None, :]
        values = values.masked_fill(~valid, torch.finfo(values.dtype).min)
    scores = values.max(-1).values.float()
    if am is not None:
        scores = scores * (am if pairwise else am[:, None, :])
    scores = scores.sum(-1)
    if bm is not None:
        scores = scores.masked_fill(~bm.any(-1), -1e9)
    return scores


@pytest.mark.parametrize("pairwise", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("device", DEVICES)
def test_masked_scores_and_gradients(kernel, pairwise, dtype, device, monkeypatch):
    fused(kernel)

    def unexpected_reference(*args, **kwargs):
        pytest.fail("Expected the fused provider, got reference scoring")

    monkeypatch.setattr(kernel.layers, "_reference", unexpected_reference)
    torch.manual_seed(313)
    a = F.normalize(torch.randn(3, 17, 64, device=device), dim=-1).to(dtype).requires_grad_()
    b = F.normalize(torch.randn(3, 37, 64, device=device), dim=-1).to(dtype).requires_grad_()
    am = torch.ones(a.shape[:2], dtype=torch.bool, device=device)
    bm = torch.ones(b.shape[:2], dtype=torch.bool, device=device)
    am[0] = False
    am[:, 2::5] = False
    bm[1] = False
    bm[:, 3::7] = False
    operation = kernel.layers.MaxSimPairwise() if pairwise else kernel.layers.MaxSim()
    expected = reference(a.float(), b.float(), am, bm, pairwise)
    observed = operation(a, b, am, bm)
    torch.testing.assert_close(observed, expected, atol=0.005, rtol=0.005)
    weights = torch.randn_like(observed)
    expected_grads = torch.autograd.grad(expected, (a, b), weights)
    observed_grads = torch.autograd.grad(observed, (a, b), weights)
    for actual, target in zip(observed_grads, expected_grads):
        assert actual.dtype == dtype and relative_error(actual, target) < 0.03
        if dtype == torch.float32:  # the gradient is not rounded to half precision on the way out
            assert not torch.equal(actual, actual.half().float())


@pytest.mark.parametrize("pairwise", [False, True])
@pytest.mark.parametrize("trainable", ["queries", "documents"])
def test_gradient_for_one_side_only(kernel, pairwise, trainable):
    fused(kernel)
    torch.manual_seed(5)
    a = F.normalize(torch.randn(3, 17, 64, device="mps"), dim=-1).half()
    b = F.normalize(torch.randn(3, 37, 64, device="mps"), dim=-1).half()
    am = torch.rand(3, 17, device="mps") > 0.2
    bm = torch.rand(3, 37, device="mps") > 0.2
    trained = (a if trainable == "queries" else b).requires_grad_()
    operation = kernel.layers.MaxSimPairwise() if pairwise else kernel.layers.MaxSim()
    expected = reference(a.float(), b.float(), am, bm, pairwise)
    observed = operation(a, b, am, bm)
    weights = torch.randn_like(observed)
    (actual,) = torch.autograd.grad(observed, trained, weights)
    (target,) = torch.autograd.grad(expected, trained, weights)
    assert relative_error(actual, target) < 0.03


@pytest.mark.parametrize("dim", [4, 77, 100])
def test_unaligned_dimension_and_lengths(kernel, dim):
    fused(kernel)
    torch.manual_seed(11)
    a, b = torch.randn(5, 19, dim, device="mps").half(), torch.randn(37, 41, dim, device="mps").half()
    # Not normalized, so reads past the embedding dimension would change the scores.
    observed = kernel.layers.MaxSim()(a, b, None, None)
    torch.testing.assert_close(observed, reference(a.float(), b.float(), None, None, False), atol=1e-2, rtol=1e-3)


def test_nan_propagates_like_the_reference(kernel):
    fused(kernel)
    torch.manual_seed(3)
    a, b = torch.randn(2, 5, 32, device="mps").half(), torch.randn(3, 9, 32, device="mps").half()
    am, bm = torch.ones(2, 5, dtype=torch.bool, device="mps"), torch.ones(3, 9, dtype=torch.bool, device="mps")
    a[0, 1], am[0, 1] = float("nan"), False  # a masked query token still adds max * 0
    b[1, 4] = float("nan")  # a valid document token wins the maximum
    b[2, 0], bm[2, 0] = float("nan"), False  # a masked document token is ignored
    observed = kernel.layers.MaxSim()(a, b, am, bm)
    assert observed.isnan().tolist() == [[True, True, True], [False, True, False]]
    torch.testing.assert_close(
        observed, reference(a.float(), b.float(), am, bm, False), atol=0.005, rtol=0.005, equal_nan=True
    )


def test_masked_query_token_propagates_a_nan_grade(kernel):
    fused(kernel)
    torch.manual_seed(3)
    a, b = torch.randn(2, 5, 32, device="mps").half(), torch.randn(3, 9, 32, device="mps").half()
    am = torch.ones(2, 5, dtype=torch.bool, device="mps")
    a[0, 1], am[0, 1] = float("nan"), False  # a masked query token still carries a * 0 semantics
    a, b = a.requires_grad_(), b.requires_grad_()
    observed = kernel.layers.MaxSim()(a, b, am, None)
    weights = torch.randn_like(observed)
    weights[0] = float("nan")  # a NaN grade reaches the masked token: 0 * NaN must stay NaN
    grad_a, grad_b = torch.autograd.grad(observed, (a, b), weights)
    assert grad_a[0, 1].isnan().all()
    assert grad_b.isnan().any()


def test_mask_bytes_do_not_scale_the_gradient(kernel):
    fused(kernel)
    torch.manual_seed(3)
    a = F.normalize(torch.randn(2, 3, 16, device="mps"), dim=-1).half().requires_grad_()
    b = F.normalize(torch.randn(2, 4, 16, device="mps"), dim=-1).half().requires_grad_()
    # A True byte is not always the value 1, so the shader must read the mask as a truth value.
    padded = torch.full((2, 3), 255, dtype=torch.uint8, device="mps").view(torch.bool)
    canonical = torch.ones(2, 3, dtype=torch.bool, device="mps")
    weights = torch.randn_like(kernel.layers.MaxSim()(a, b, canonical, None))
    gradients = {}
    for name, mask in (("canonical", canonical), ("padded", padded)):
        observed = kernel.layers.MaxSim()(a, b, mask, None)
        gradients[name] = torch.autograd.grad(observed, (a, b), weights)
    for actual, target in zip(gradients["canonical"], gradients["padded"]):
        torch.testing.assert_close(actual, target)


def test_negative_views_keep_the_gradient_sign(kernel):
    fused(kernel)
    torch.manual_seed(3)
    a = F.normalize(torch.randn(2, 3, 16, device="mps"), dim=-1).half().requires_grad_()
    b = F.normalize(torch.randn(2, 4, 16, device="mps"), dim=-1).half().requires_grad_()
    queries, documents = torch._neg_view(a), torch._neg_view(b)
    observed = kernel.layers.MaxSim()(queries, documents, None, None)
    expected = reference(queries.float(), documents.float(), None, None, False)
    torch.testing.assert_close(observed, expected, atol=0.005, rtol=0.005)
    weights = torch._neg_view(torch.randn_like(observed))
    for actual, target in zip(
        torch.autograd.grad(observed, (queries, documents), weights),
        torch.autograd.grad(expected, (queries, documents), weights),
    ):
        assert actual.dtype == torch.float16 and relative_error(actual, target) < 0.03


def test_a_masked_token_never_wins_the_maximum(kernel):
    fused(kernel)
    a = torch.ones(1, 1, 4, device="mps").half().requires_grad_()
    b = torch.tensor([[[1.0, 1.0, 1.0, 1.0], [-float("inf")] * 4]], device="mps").half().requires_grad_()
    bm = torch.tensor([[False, True]], device="mps")
    observed = kernel.layers.MaxSim()(a, b, None, bm)
    expected = reference(a.float(), b.float(), None, bm, False)
    # The reference fills masked columns with the lowest float32, so a valid -inf loses to the
    # fill and no gradient flows to the document.
    assert torch.equal(observed, expected)
    grad_a, grad_b = torch.autograd.grad(observed, (a, b), torch.ones_like(observed))
    assert grad_a.abs().sum() == 0 and grad_b.abs().sum() == 0


@pytest.mark.parametrize("masked", [False, True])
def test_columns_past_the_document_never_win_the_maximum(kernel, masked):
    fused(kernel)
    a = torch.ones(1, 1, 4, device="mps").half()
    b = torch.ones(2, 2, 4, device="mps").half()
    b[0] = -float("inf")  # every score of the first document is -inf
    b.requires_grad_()
    bm = torch.ones(2, 2, dtype=torch.bool, device="mps") if masked else None
    observed = kernel.layers.MaxSim()(a, b, None, bm)
    expected = reference(a.float(), b.float(), None, bm, False)
    assert torch.equal(observed, expected)
    (actual,) = torch.autograd.grad(observed, b, torch.ones_like(observed))
    (target,) = torch.autograd.grad(expected, b, torch.ones_like(expected))
    torch.testing.assert_close(actual[1], target[1])  # the second document gets only its own gradient


def test_a_masked_nan_row_does_not_reach_the_query_gradient(kernel):
    fused(kernel)
    a = torch.ones(1, 1, 4, device="mps").half().requires_grad_()
    b = torch.tensor([[[2.0, 2.0, 2.0, 2.0], [float("nan")] * 4]], device="mps").half().requires_grad_()
    bm = torch.tensor([[True, False]], device="mps")
    observed = kernel.layers.MaxSim()(a, b, None, bm)
    grad_a, grad_b = torch.autograd.grad(observed, (a, b), torch.ones_like(observed))
    # The backward reads only the winning row. The dense reference evaluates 0 * NaN on the
    # losing row and returns NaN here.
    torch.testing.assert_close(grad_a.float(), torch.full((1, 1, 4), 2.0, device="mps"))
    torch.testing.assert_close(grad_b[0, 0].float(), torch.ones(4, device="mps"))
    assert grad_b[0, 1].abs().sum() == 0


@pytest.mark.parametrize("numeric", [lambda m: m.float() * 0.5, lambda m: m.to(torch.uint8)], ids=["float", "uint8"])
def test_document_mask_may_be_numeric(kernel, numeric):
    fused(kernel)
    torch.manual_seed(9)
    a, b = torch.randn(2, 6, 32, device="mps").half(), torch.randn(4, 12, 32, device="mps").half()
    bm = torch.rand(4, 12, device="mps") > 0.3
    bm[1] = False
    observed = kernel.layers.MaxSim()(a, b, None, numeric(bm))
    torch.testing.assert_close(observed, reference(a.float(), b.float(), None, bm, False), atol=0.005, rtol=0.005)


def test_non_contiguous_inputs_keep_the_gradients(kernel):
    fused(kernel)
    torch.manual_seed(23)
    a = torch.randn(3, 34, 2, 64, device="mps").half()[:, :, 0].requires_grad_()
    b = torch.randn(5, 74, 2, 64, device="mps").half()[:, :, 1].requires_grad_()
    assert not a.is_contiguous() and not b.is_contiguous()
    observed = kernel.layers.MaxSim()(a, b, None, None)
    expected = reference(a.contiguous().float(), b.contiguous().float(), None, None, False)
    torch.testing.assert_close(observed, expected, atol=0.005, rtol=0.005)
    weights = torch.randn_like(observed)
    for actual, target in zip(
        torch.autograd.grad((observed * weights).sum(), (a, b)),
        torch.autograd.grad((expected * weights).sum(), (a, b)),
    ):
        assert actual.dtype == torch.float16 and relative_error(actual, target) < 0.03


def test_invalid_inputs_raise(kernel):
    metal = fused(kernel)
    a, b = torch.randn(2, 5, 16, device="mps").half(), torch.randn(3, 7, 16, device="mps").half()

    def ones(*shape):
        return torch.ones(*shape, dtype=torch.bool, device="mps")

    for args, match in [
        ((a, b[..., :8], None, None, False), "Incompatible shapes"),
        ((a[0], b, None, None, False), "Incompatible shapes"),
        ((a, b, None, None, True), "Incompatible shapes"),
        ((a, b[:, :0], None, None, False), "Empty inputs"),
        ((a, b, ones(5), None, False), "2D mask"),
        ((a, b, None, ones(2, 7), False), "expand"),
    ]:
        with pytest.raises((ValueError, RuntimeError), match=match):
            metal.maxsim(*args)


def test_too_many_document_tokens_raise(kernel):
    metal = fused(kernel)
    a = torch.randn(1, 1, 4, device="mps").half()
    for documents in (2**31, 2**32):
        # A stride-zero view holds the shape without allocating it.
        b = torch.randn(1, 1, 4, device="mps").half().as_strided((documents, 1, 4), (0, 4, 1))
        with pytest.raises(ValueError, match="32-bit"):
            metal.maxsim(a, b, None, None, False)


def test_exotic_dtype_raw_backward_raises_a_clear_error(kernel):
    metal = fused(kernel)
    torch.manual_seed(3)
    # MPS cannot hold float64 tensors at all, so the dtype that reaches the backward error on
    # device is float8: the layer routes it to the reference, the raw call scores it like the
    # published kernel by converting to fp16, and the backward reads the originals.
    a = F.normalize(torch.randn(2, 5, 16, device="mps"), dim=-1).to(torch.float8_e4m3fn).requires_grad_()
    b = F.normalize(torch.randn(3, 7, 16, device="mps"), dim=-1).to(torch.float8_e4m3fn).requires_grad_()
    observed = metal.maxsim(a, b, None, None, False)
    torch.testing.assert_close(observed, reference(a.float(), b.float(), None, None, False), atol=1e-2, rtol=1e-3)
    with pytest.raises(RuntimeError, match="cannot read torch.float8_e4m3fn"):
        torch.autograd.grad(observed.sum(), (a, b))


def test_double_backward_is_not_supported(kernel):
    fused(kernel)
    a = torch.randn(2, 5, 16, device="mps").half().requires_grad_()
    b = torch.randn(3, 7, 16, device="mps").half().requires_grad_()
    (grad,) = torch.autograd.grad(kernel.layers.MaxSim()(a, b, None, None).sum(), a, create_graph=True)
    assert not grad.requires_grad


def test_probe_and_shaders_are_compiled_once(kernel):
    metal = fused(kernel)
    a, b = torch.randn(2, 5, 16, device="mps").half(), torch.randn(3, 7, 16, device="mps").half()
    kernel.layers.MaxSim()(a, b, None, None)
    misses = metal._library.cache_info().misses
    kernel.layers.MaxSim()(a, b, None, None)
    assert metal._library.cache_info().misses == misses
    assert metal._layout.cache_info().misses == kernel.layers._has_metal.cache_info().misses == 1


@pytest.mark.parametrize("pairwise", [False, True])
def test_reference_contract(kernel, pairwise):
    a = torch.randn(3, 17, 64, requires_grad=True)
    b = torch.randn(3, 37, 64, requires_grad=True)
    am = torch.rand(3, 17)
    bm = torch.rand(3, 37) > 0.3
    bm[1] = False  # a document without any token scores -1e9
    operation = kernel.layers.MaxSimPairwise() if pairwise else kernel.layers.MaxSim()
    expected = reference(a, b, am, bm, pairwise)
    torch.testing.assert_close(operation(a, b, am, bm), expected)
    torch.testing.assert_close(operation(a, b, None, None), reference(a, b, None, None, pairwise))
    compiled = torch.compile(operation, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(a, b, am, bm), expected)
    empty = operation(a, b[:, :0], am, bm[:, :0])
    assert empty.shape == expected.shape and (empty == -1e9).all()
    torch.autograd.grad(empty.sum(), (a, b))


@pytest.mark.parametrize("device", DEVICES)
def test_ties_send_the_gradient_to_the_first_document_token(kernel, device):
    fused(kernel)
    token = F.pad(torch.tensor([1.0, 0.5, -0.5, 0.25], device=device), (0, 12))
    a = token.expand(1, 16, 16).half().requires_grad_()
    b = F.pad(torch.stack([-token, token * 0.5, token * 0.5, token * 0.5, token]), (0, 0, 0, 27)).unsqueeze(0)
    b[0, 16] = token  # ties with token 4 from another lane of the Metal kernel
    b = b.half().requires_grad_()
    score = kernel.layers.MaxSim()(a, b, None, None)
    score.sum().backward()
    assert score.item() == pytest.approx(25.0)
    assert b.grad[0].float().abs().sum(-1).tolist() == [0.0] * 4 + [36.0] + [0.0] * 27


def test_many_documents_backward(kernel):
    fused(kernel)
    torch.manual_seed(7)
    a = F.normalize(torch.randn(8, 20, 300, device="mps"), dim=-1).half().requires_grad_()
    b = F.normalize(torch.randn(2500, 3, 300, device="mps"), dim=-1).half().requires_grad_()
    bm = torch.rand(2500, 3, device="mps") > 0.3
    observed = kernel.layers.MaxSim()(a, b, None, bm)
    expected = reference(a.float(), b.float(), None, bm, False)
    torch.testing.assert_close(observed, expected, atol=0.005, rtol=0.005)
    weights = torch.randn_like(observed)
    for actual, target in zip(
        torch.autograd.grad(observed, (a, b), weights), torch.autograd.grad(expected, (a, b), weights)
    ):
        assert (actual.float() - target.float()).norm() / target.float().norm() < 0.03
