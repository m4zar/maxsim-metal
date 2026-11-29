"""Preserve ST scoring semantics while using a Metal kernel on Apple GPUs."""

from __future__ import annotations

import functools

import torch
from torch import nn


@functools.cache
def _has_metal():
    if not torch.backends.mps.is_available() or "Apple" not in getattr(torch.backends.mps, "get_name", str)():
        return False
    try:
        from ._metal import _library

        _library(128, False, False)
    except (RuntimeError, SyntaxError):
        return False
    return True


def _reference(a, b, a_mask, b_mask, pairwise):
    shape = (len(a),) if pairwise else (len(a), len(b))
    if b.shape[1] == 0:
        return (a.float().sum() + b.float().sum()) * 0 + a.new_full(shape, -1e9, dtype=torch.float32)
    scores = torch.einsum("bsh,bth->bst" if pairwise else "ash,bth->abst", a, b)
    if b_mask is not None:
        mask = b_mask[:, None, :] if pairwise else b_mask[None, :, None, :]
        scores = scores.masked_fill(~mask.bool(), torch.finfo(scores.dtype).min)
    scores = scores.max(-1).values.float()
    if a_mask is not None:
        scores = scores * (a_mask if pairwise else a_mask[:, None, :])
    scores = scores.sum(-1)
    if b_mask is not None:
        scores = scores.masked_fill(~b_mask.bool().any(-1), -1e9)
    return scores


def _st_scores(a, b, a_mask, b_mask, pairwise):
    from sentence_transformers.util.similarity import _fill_empty_document_scores

    if b.shape[1] == 0:
        shape = (len(b),) if pairwise else (len(a), len(b))
        empty = torch.ones(shape, dtype=torch.bool, device=b.device)
        return _fill_empty_document_scores(torch.zeros(shape, dtype=torch.float32, device=b.device), empty)
    scores = torch.einsum("bsh,bth->bst" if pairwise else "ash,bth->abst", a, b)
    if b_mask is not None:
        mask = b_mask[:, None, :] if pairwise else b_mask[None, :, None, :]
        # ST fills in place, which makes autograd copy the largest tensor in backward.
        scores = scores.masked_fill(~mask.bool(), torch.finfo(scores.dtype).min)
    scores = scores.max(-1).values.float()
    if a_mask is not None:
        scores = scores * (a_mask if pairwise else a_mask[:, None, :])
    scores = scores.sum(-1)
    if b_mask is not None:
        scores = _fill_empty_document_scores(scores, ~b_mask.bool().any(-1))
    return scores


def _score(layer, a, b, a_mask, b_mask, pairwise):
    if (
        torch.compiler.is_compiling()
        or a.device.type != "mps"
        or not _has_metal()
        or a.dtype not in {torch.float16, torch.bfloat16, torch.float32}
        or a.dtype != b.dtype
        or a.numel() == 0
        or b.numel() == 0
        or (a_mask is not None and a_mask.dtype != torch.bool)
        or (
            b.requires_grad
            and torch.is_grad_enabled()
            and torch.are_deterministic_algorithms_enabled()
            and not torch.is_deterministic_algorithms_warn_only_enabled()
        )
    ):
        # Used on its own, a layer has no original to fall back to.
        if isinstance(layer, (MaxSim, MaxSimPairwise)):
            return _reference(a, b, a_mask, b_mask, pairwise)
        if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
            return _st_scores(a, b, a_mask, b_mask, pairwise)
        return type(layer).forward(layer, a, b, a_mask, b_mask)

    from ._metal import maxsim

    result = maxsim(a, b, a_mask, b_mask, pairwise)
    if b_mask is not None:
        result = result.masked_fill(~b_mask.bool().any(-1), -1e9)
    return result


class MaxSim(nn.Module):
    has_backward = True
    can_torch_compile = False

    def forward(self, a, b, a_mask, b_mask):
        return _score(self, a, b, a_mask, b_mask, False)


class MaxSimPairwise(nn.Module):
    has_backward = True
    can_torch_compile = False

    def forward(self, a, b, a_mask, b_mask):
        return _score(self, a, b, a_mask, b_mask, True)


__all__ = ["MaxSim", "MaxSimPairwise"]
