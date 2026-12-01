"""Metal 4 tensor-op MaxSim for Apple GPUs."""

from __future__ import annotations

import functools

import torch
from torch.autograd.function import once_differentiable

_HEADER = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define COOPERATIVE_TENSORS                                                                                \
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(                                              \
      16, 32, 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);     \
  mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;                                                 \
  auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();                          \
  auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();                         \
  auto ct_c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ct_a)>,          \
                                                             remove_addrspace_t<decltype(ct_b)>, float>();
"""

_PROBE = r"""
#define DUMP(ct, first, n)                                                                                 \
  for (ushort i = 0; i < n; ++i)                                                                           \
    out[lane * 40 + first + i] = ct.get_capacity() == n && ct.is_valid_element(i)                          \
        ? int2(ct.get_multidimensional_index(i)[0], ct.get_multidimensional_index(i)[1]) : int2(-1);

// (column, row) of every element of the three cooperative tensors, lane by lane.
kernel void layout(device int2* out [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
  COOPERATIVE_TENSORS
  DUMP(ct_a, 0, 8) DUMP(ct_b, 8, 16) DUMP(ct_c, 24, 16)
}
"""

_SHADER = r"""
// Measured by _layout: element i of a lane sits at its element 0 plus A_OFF[i] or B_OFF[i] (column, row). Every
// lane holds columns C_COL of rows C_ROW of C (element c_elem[c][r]); lanes holding a row differ in ROW_LANES.
constant short2 a_off[8] = A_OFF;
constant short2 b_off[16] = B_OFF;
constant short c_col[C_COLS] = C_COL;
constant short c_row[C_ROWS] = C_ROW;
constant ushort c_elem[C_COLS][C_ROWS] = C_ELEM;

// SRC selects the element type of the a and b buffers: 0 fp16, 1 fp32, 2 bf16 (the top 16 bits of an
// fp32). Non-fp16 inputs are rounded to fp16 while loading tiles, exactly as torch.Tensor.half() rounds
// them, instead of a separate conversion pass before the shader.
#if SRC == 1
typedef float src_t;
#define TO_HALF(v) half(v)
#elif SRC == 2
typedef ushort src_t;  // bf16 bits
#define TO_HALF(v) half(as_type<float>((uint)(v) << 16))
#else
typedef half src_t;
#define TO_HALF(v) (v)
#endif

// Eight elements of a tile at (row0, col0) of a (rows x DIM) matrix that spans SPAN rows; outside the matrix, 0.
template <uint SPAN>
METAL_FUNC vec<half, 8> load8(constant short2* off, device const src_t* src, uint row0, uint col0, uint rows,
                              uint r, uint c) {
  vec<half, 8> v;
  if (row0 + SPAN <= rows && col0 + 16 <= DIM) {
    for (ushort i = 0; i < 8; ++i) v[i] = TO_HALF(src[(ulong)(r + off[i].y) * DIM + c + off[i].x]);
  } else {
    for (ushort i = 0; i < 8; ++i) {
      const uint y = r + off[i].y, x = c + off[i].x;
      v[i] = (y < rows && x < DIM) ? TO_HALF(src[(ulong)y * DIM + x]) : half(0);
    }
  }
  return v;
}

inline bool is_nan(float v) { return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u; }

// NaN beats every number; otherwise the larger value wins and ties go to the smaller doc token index.
inline bool better(float v, uint j, float bv, uint bj) {
  return is_nan(bv) ? is_nan(v) && j < bj : is_nan(v) || v > bv || (v == bv && j < bj);
}

// One simdgroup scores one (query, doc) pair, 16 query tokens at a time, against 32 doc tokens per step.
// idx receives, per query token, the row of b (n * Ld + doc token) that attains the maximum.
kernel void maxsim(
    device const src_t* a [[buffer(0)]],  // (Q, Lq, D)
    device const src_t* b [[buffer(1)]],  // (N, Ld, D)
    device const uchar* am [[buffer(2)]],   // (Q, Lq)
    device const uchar* bm [[buffer(3)]],   // (N, Ld)
    device float* out [[buffer(4)]],        // (Q, N), or (N) when PAIR
    constant uint& N [[buffer(5)]],
    constant uint& Lq [[buffer(6)]],
    constant uint& Ld [[buffer(7)]],
    constant uint& has_am [[buffer(8)]],
    constant uint& has_bm [[buffer(9)]],
    device int* idx [[buffer(10)]],         // (Q * N, Lq), or (N, Lq) when PAIR; written when WIDX
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.y;
  const uint q = PAIR ? n : tg.x;
  const ulong oi = PAIR ? (ulong)n : (ulong)q * N + n;
  device const src_t* aq = a + (ulong)q * Lq * DIM;
  device const src_t* bdoc = b + (ulong)n * Ld * DIM;
  device const uchar* bmask = bm + (ulong)n * Ld;
  COOPERATIVE_TENSORS
  const auto ia = ct_a.get_multidimensional_index(ushort(0)), ib = ct_b.get_multidimensional_index(ushort(0)),
             ic = ct_c.get_multidimensional_index(ushort(0));

  float total = 0.0f;
  uint nv = 0;  // 1 once the document shows a valid token, so an empty one can be scored in the shader
  for (uint qb = 0; qb < (Lq + 15) / 16; ++qb) {
    float rmax[C_ROWS];    // running max of each query row this lane holds
    uint ri[C_ROWS] = {};  // and the doc token that attains it
    for (ushort s = 0; s < C_ROWS; ++s) rmax[s] = -INFINITY;
    for (uint j0 = 0; j0 < Ld; j0 += 32) {
      for (ushort i = 0; i < 16; ++i) ct_c[i] = 0.0f;
      for (uint k = 0; k < (DIM + 15) / 16; ++k) {
        const uint d = k * 16, ra = qb * 16 + ia[1], rb = j0 + ib[1];
        const vec<half, 8> fa = load8<16>(a_off, aq, qb * 16, d, Lq, ra, d + ia[0]);
        const vec<half, 8> fb0 = load8<B_SPAN0>(b_off, bdoc, j0, d, Ld, rb, d + ib[0]);
        const vec<half, 8> fb1 = load8<B_SPAN1>(b_off + 8, bdoc, j0, d, Ld, rb, d + ib[0]);
        // Loading into vectors first, not into the cooperative tensors, lets the compiler combine the loads.
        for (ushort i = 0; i < 8; ++i) { ct_a[i] = fa[i]; ct_b[i] = fb0[i]; ct_b[8 + i] = fb1[i]; }
        op.run(ct_a, ct_b, ct_c);
      }
      for (ushort c = 0; c < C_COLS; ++c) {
        const uint col = j0 + ic[0] + c_col[c];
        const bool valid = col < Ld && (!has_bm || bmask[col]);
        if (valid) nv = 1;
        for (ushort s = 0; s < C_ROWS; ++s) {
          const float v = ct_c[c_elem[c][s]];
          if (valid && better(v, col, rmax[s], ri[s])) { rmax[s] = v; ri[s] = col; }
        }
      }
    }
    for (ushort s = 0; s < C_ROWS; ++s) {
      for (ushort m = 1; m < 32; m <<= 1) {
        const float o = simd_shuffle_xor(rmax[s], m);
        const uint p = simd_shuffle_xor(ri[s], m);
        if ((ROW_LANES & m) && better(o, p, rmax[s], ri[s])) { rmax[s] = o; ri[s] = p; }
      }
      const uint tok = qb * 16 + ic[1] + c_row[s];
      if (tok < Lq && (lane & ROW_LANES) == 0) {
        // A masked query token adds max * 0, as in _reference, so NaN and inf still propagate.
        total += (has_am && !am[(ulong)q * Lq + tok]) ? rmax[s] * 0.0f : rmax[s];
        if (WIDX) idx[oi * Lq + tok] = (int)(n * Ld + ri[s]);
      }
    }
  }
  total = simd_sum(total);
  if (has_bm && simd_sum(nv) == 0) total = -1e9;  // a document without a valid token, as _reference scores it
  if (lane == 0) out[oi] = total;
}
"""


@functools.cache
def _layout():
    """Defines that place every cooperative tensor element on this GPU, read from a probe kernel."""
    coords = torch.empty(32, 40, 2, dtype=torch.int32, device="mps")
    torch.mps.compile_shader(_HEADER + _PROBE).layout(coords, threads=[32], group_size=[32])
    return _defines(coords.cpu())


def _defines(coords):
    """Shader defines for probed (lane, element, column/row) coordinates; raises if the shader cannot use them."""
    a, b, c = coords.split([8, 16, 16], dim=1)
    offsets, ok = [t[0] - t[0, 0] for t in (a, b, c)], True
    for t, o, width in zip((a, b, c), offsets, (16, 16, 32)):  # same offsets on every lane, each cell once
        col, cells = t[..., 0], (t[..., 1] * width + t[..., 0]).flatten().sort().values
        ok &= bool((t - t[:, :1] == o).all() and (col >= 0).all() and (col < width).all())
        ok &= cells.equal(torch.arange(cells.numel()))
    cols, rows = sorted(set(offsets[2][:, 0].tolist())), sorted(set(offsets[2][:, 1].tolist()))
    lanes, base = torch.arange(32), c[:, 0, 1]
    same, xor = base[:, None] == base, lanes[:, None] ^ lanes  # lanes that hold the same rows of C
    bits = functools.reduce(int.__or__, xor[0][same[0]].tolist())
    held = (base[(lanes & bits) == 0, None] + torch.tensor(rows)).flatten().sort().values
    if not (ok and len(cols) * len(rows) == 16 and same.equal((xor & ~bits) == 0) and held.equal(torch.arange(16))):
        raise RuntimeError("Unsupported cooperative tensor layout")
    elem = [[offsets[2].tolist().index([x, y]) for y in rows] for x in cols]
    span = (b[..., 1].view(32, 2, 8).amax(dim=(0, 2)) + 1).tolist()
    defines = {"A_OFF": offsets[0].tolist(), "B_OFF": offsets[1].tolist(), "C_COL": cols, "C_ROW": rows}
    defines.update(C_ELEM=elem, C_COLS=len(cols), C_ROWS=len(rows), ROW_LANES=bits, B_SPAN0=span[0], B_SPAN1=span[1])
    return "\n".join(f"#define {k} {str(v).replace('[', '{').replace(']', '}')}" for k, v in defines.items())


@functools.cache
def _library(dim: int, pairwise: bool, with_idx: bool, src: int = 0):
    defines = (
        f"#define DIM {dim}\n#define PAIR {int(pairwise)}\n#define WIDX {int(with_idx)}\n#define SRC {src}\n"
        f"{_layout()}\n"
    )
    return torch.mps.compile_shader(_HEADER + defines + _SHADER)


# The backward gathers the original inputs, so the shader reads the caller's dtype; bfloat16
# arrives as raw bits and is shifted into a float32 on load.
_BACKWARD_TYPES = {torch.float16: ("half", 0), torch.float32: ("float", 0), torch.bfloat16: ("ushort", 1)}

_BACKWARD_SHADER = r"""
#include <metal_stdlib>
using namespace metal;

// Backward of maxsim. One simdgroup per (query, query token) -- (pair, token) when PAIR --
// walks the documents in order, gathers each winning row through idx, and accumulates both
// gradients in fp32 without materializing the gather: grad_a in registers, grad_b through
// atomics, the same accumulation index_add_ would do. Lane l owns dims l, l + 32, ..., so
// every lane step covers one coalesced row segment; a wide D adds passes of eight per lane.
METAL_FUNC float a_at(device const AT* p, ulong i) {
    return A_SHIFT ? as_type<float>(uint(p[i]) << 16) : float(p[i]);
}
METAL_FUNC float b_at(device const BT* p, ulong i) {
    return B_SHIFT ? as_type<float>(uint(p[i]) << 16) : float(p[i]);
}

kernel void maxsim_backward(
    device const float* grad [[buffer(0)]],  // (Q, N), or (N) when PAIR
    device const AT* a [[buffer(1)]],         // (Q, Lq, D), or (N, Lq, D) when PAIR
    device const BT* b [[buffer(2)]],         // (N, Ld, D)
    device const uchar* am [[buffer(3)]],     // (Q, Lq); a placeholder without a mask
    device const int* idx [[buffer(4)]],      // (Q * N, Lq), or (N, Lq) when PAIR
    device float* ga [[buffer(5)]],           // (Q, Lq, D); a placeholder unless grad_a is needed
    device float* gb [[buffer(6)]],           // (N, Ld, D); a placeholder unless grad_b is needed
    constant uint& N [[buffer(7)]],
    constant uint& Lq [[buffer(8)]],
    constant uint& Ld [[buffer(9)]],
    constant uint& has_am [[buffer(10)]],
    constant uint& grad_a [[buffer(11)]],
    constant uint& grad_b [[buffer(12)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint s = tg.y % Lq, q = tg.y / Lq;  // q is the pair index when PAIR
  const uint J = (DIM + 31) / 32;           // dims each lane owns, strided by 32
  for (uint j0 = 0; j0 < J; j0 += 8) {     // a pass keeps eight dims per lane in registers
    const uint jn = min(J - j0, 8u);
    float av[8], acc[8];
    for (uint jj = 0; jj < jn; ++jj) {
      const uint d = lane + 32 * (j0 + jj);
      av[jj] = d < DIM ? a_at(a, (ulong)(q * Lq + s) * DIM + d) : 0.0f;
      acc[jj] = 0.0f;
    }
    // A pair has no document axis: its walk is the pair's own index, folded away at compile time.
    for (uint m = PAIR ? q : 0u; m < (PAIR ? q + 1u : N); ++m) {
      const uint oi = PAIR ? q : q * N + m;
      // A multiply, never a select: a masked token with a NaN grade still propagates it.
      float w = PAIR ? grad[q] : grad[q * N + m];
      if (has_am) w *= (float)am[(ulong)q * Lq + s];
      const uint row = (uint)idx[(ulong)oi * Lq + s];
      for (uint jj = 0; jj < jn; ++jj) {
        const uint d = lane + 32 * (j0 + jj);
        if (d < DIM) {
          if (grad_a) acc[jj] += w * b_at(b, (ulong)row * DIM + d);
          if (grad_b)
            atomic_fetch_add_explicit((device atomic_float*)&gb[(ulong)row * DIM + d], w * av[jj],
                                      memory_order_relaxed);
        }
      }
    }
    if (grad_a) {
      for (uint jj = 0; jj < jn; ++jj) {
        const uint d = lane + 32 * (j0 + jj);
        if (d < DIM) ga[(ulong)(q * Lq + s) * DIM + d] = acc[jj];
      }
    }
  }
}
"""


@functools.cache
def _backward_library(dim: int, pairwise: bool, a_type: tuple, b_type: tuple):
    defines = f"#define DIM {dim}\n#define PAIR {int(pairwise)}\n"
    defines += f"#define AT {a_type[0]}\n#define A_SHIFT {a_type[1]}\n#define BT {b_type[0]}\n#define B_SHIFT {b_type[1]}\n"
    return torch.mps.compile_shader(defines + _BACKWARD_SHADER)


def _mask(mask, shape):
    if mask is not None and mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got {mask.ndim}D")
    if mask is not None and mask.dtype == torch.bool and mask.is_contiguous() and tuple(mask.shape) == tuple(shape):
        return mask  # one byte per element, as the shader reads it
    return None if mask is None else mask.bool().expand(shape).to(torch.uint8).contiguous()


class _MaxSim(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, a_mask, b_mask, pairwise):
        originals = a, b
        (Q, Lq, D), (N, Ld, _) = a.shape, b.shape
        with_idx = any(ctx.needs_input_grad[:2])
        src = 0 if with_idx else {torch.float32: 1, torch.bfloat16: 2}.get(a.dtype, 0)
        if src:
            # No gradient is needed, so the shader rounds fp32 or bf16 to fp16 while loading tiles.
            a, b = a.contiguous(), b.contiguous()
        else:
            # With a gradient, inputs keep being converted up front: the backward reads the
            # originals, but reading them directly here would stream twice the bytes inside the
            # matmul and measured ~40% slower at the large fp32 training shapes.
            a, b = a.half().contiguous(), b.half().contiguous()
        scores = torch.empty(N if pairwise else (Q, N), dtype=torch.float32, device=a.device)
        idx = torch.empty(N * (1 if pairwise else Q) * Lq if with_idx else 1, dtype=torch.int32, device=a.device)
        # The shader takes every buffer, so an unused mask or index gets a placeholder.
        masks = [scores if m is None else m for m in (a_mask, b_mask)]
        flags = [int(m is not None) for m in (a_mask, b_mask)]
        _library(D, pairwise, with_idx, src).maxsim(
            a, b, *masks, scores, N, Lq, Ld, *flags, idx, threads=[32 * (1 if pairwise else Q), N], group_size=[32, 1]
        )
        # Save the original inputs, not the fp16 copies: the copies die with the forward, the
        # originals are alive in the caller's graph anyway, and the backward then gathers the
        # precision the user passed in (-704 MiB at 16 x 5000 x 512 fp32, measured). The same
        # choice as the lik Triton kernels; the backward is no longer the exact adjoint of the
        # fp16 forward, which once_differentiable already forbids differentiating through.
        ctx.pairwise = pairwise
        ctx.save_for_backward(*originals, a_mask, b_mask, idx)
        return scores

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        a, b, a_mask, b_mask, idx = ctx.saved_tensors
        if a.shape[0] == 0 or a.shape[1] == 0 or b.shape[1] == 0:
            # Without document tokens idx points into an empty buffer, and without queries or
            # query tokens there is no group to dispatch: the reference leaves every gradient at zero.
            return (
                torch.zeros(a.shape, dtype=torch.float32, device=a.device) if ctx.needs_input_grad[0] else None,
                torch.zeros(b.shape, dtype=torch.float32, device=a.device) if ctx.needs_input_grad[1] else None,
                None, None, None,
            )
        # The shader scores documents without a valid token -1e9 directly, so their incoming
        # gradient is zeroed here. A multiply, never a select: a NaN grade on an empty document
        # still propagates, where the masked_fill this replaced would have zeroed it.
        if b_mask is not None:
            grad = grad * b_mask.any(-1)
        grad_a = torch.empty(a.shape, dtype=torch.float32, device=a.device) if ctx.needs_input_grad[0] else None
        grad_b = torch.zeros(b.shape, dtype=torch.float32, device=a.device) if ctx.needs_input_grad[1] else None
        grad, a, b = (t if t.is_contiguous() else t.contiguous() for t in (grad, a, b))
        try:
            a_type, b_type = _BACKWARD_TYPES[a.dtype], _BACKWARD_TYPES[b.dtype]
        except KeyError as error:
            raise RuntimeError(f"the backward gathers the original inputs; the Metal path cannot read {error}") from error
        _backward_library(a.shape[2], ctx.pairwise, a_type, b_type).maxsim_backward(
            grad,
            a,
            b,
            a_mask if a_mask is not None else grad,
            idx,
            grad_a if grad_a is not None else grad,
            grad_b if grad_b is not None else grad,
            b.shape[0],
            a.shape[1],
            b.shape[1],
            int(a_mask is not None),
            int(grad_a is not None),
            int(grad_b is not None),
            threads=[32, a.shape[0] * a.shape[1]],
            group_size=[32, 1],
        )
        return grad_a, grad_b, None, None, None


def maxsim(a, b, q_mask, d_mask, pairwise):
    """Raw MaxSim scores of MPS tensors, computed in fp16; documents without a valid token score -1e9."""
    if (
        a.ndim != 3
        or b.ndim != 3
        or a.shape[-1] != b.shape[-1]
        or a.dtype != b.dtype
        or (pairwise and len(a) != len(b))
    ):
        raise ValueError(f"Incompatible shapes or dtypes {tuple(a.shape)} ({a.dtype}) and {tuple(b.shape)} ({b.dtype})")
    return _MaxSim.apply(a, b, _mask(q_mask, a.shape[:2]), _mask(d_mask, b.shape[:2]), pairwise)
