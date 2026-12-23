"""Masking of time-frequency coefficients for the inverse transforms, fused and blocked.

The denoisers reconstruct the signal from the coefficients kept by the cluster-ID map and the trim
mask: `coefficients * ((cluster_ID > 0) * trim_mask)`, or with a positive `background_weight`,
`coefficients * where(kept, 1, background_weight)`. Building the weights and the product as full
arrays costs one boolean and one complex temporary of the coefficients' size (48 ms and 82 MB on
the bundled sample). `masked_inverse` instead fills a reused buffer of a block of traces with the
masked coefficients in one numba pass and hands the block to the operator's inverse, so the peak
memory is bounded by the block size (from `get_max_memory_available_for_cats`), and the product is
computed in the coefficients' dtype (the legacy code upcast to complex128 when a background weight
was set; the kept coefficients are bit-identical in both cases).
"""

import numba as nb
import numpy as np

from cats.common.env import get_max_memory_available_for_cats

__all__ = ["mask_coefficients", "masked_inverse", "inverse_block_traces", "BUDGET_SHARE"]

# Share of the memory available to CATS that one inverse block may take. The block's bytes are
# modelled exactly (masked coefficients plus the operator's `inverse_work_bytes`) and matched the
# measured peaks within 2 %, so the remaining 20 % is a margin for the rest of the
# process and allocator fragmentation, not for the model.
BUDGET_SHARE = 0.8


def inverse_block_traces(masked_bytes_per_trace, work_bytes_per_trace, n_traces, budget=None):
    """Traces per inverse block: as many as fit `BUDGET_SHARE` of `budget` (default: the memory
    available to CATS now), at least 1 and at most `n_traces`. The memory estimate of the
    pipelines uses the same function, so the estimate and the run agree."""
    budget = get_max_memory_available_for_cats() if budget is None else budget
    per_trace = max(float(masked_bytes_per_trace) + float(work_bytes_per_trace), 1.0)
    return int(max(1, min(n_traces, BUDGET_SHARE * budget // per_trace)))


@nb.njit(["void(c8[:, :, :], c8[:, :, :], i4[:, :, :], b1[:, :, :], b1, f8, i8[:])",
          "void(c16[:, :, :], c16[:, :, :], i4[:, :, :], b1[:, :, :], b1, f8, i8[:])",
          "void(c8[:, :, :], c8[:, :, :], i8[:, :, :], b1[:, :, :], b1, f8, i8[:])",
          "void(c16[:, :, :], c16[:, :, :], i8[:, :, :], b1[:, :, :], b1, f8, i8[:])"],
         parallel=True, cache=True)
def _mask_coefficients(out, C, CID, mask, use_mask, background_weight, map_of_trace):
    """`out[t] = C[t]` where `CID[map_of_trace[t]] > 0` (and `mask[t]` when `use_mask`), else
    `C[t] * background_weight` (0 when the weight is not positive); parallel over traces."""
    n_traces, nf, nt = C.shape
    for t in nb.prange(n_traces):
        m = map_of_trace[t]
        for i in range(nf):
            for j in range(nt):
                kept = CID[m, i, j] > 0
                if use_mask and not mask[t, i, j]:
                    kept = False
                if kept:
                    out[t, i, j] = C[t, i, j]
                elif background_weight > 0.0:
                    out[t, i, j] = C[t, i, j] * background_weight
                else:
                    out[t, i, j] = 0.0


def _map_of_trace(trace_shape, cid_shape):
    """Flattened index of the cluster-ID map of every trace (aggregated axes have size 1 in `cid_shape`)."""
    if not (len(trace_shape) == len(cid_shape) and all(c in (1, s) for s, c in zip(trace_shape, cid_shape))):
        raise ValueError(f"cluster-ID trace shape {cid_shape} does not match the coefficients' trace shape {trace_shape}")
    if not trace_shape:
        return np.zeros(1, np.int64)
    index = np.indices(trace_shape).reshape(len(trace_shape), -1)
    index[[i for i, c in enumerate(cid_shape) if c == 1]] = 0
    return np.ravel_multi_index(tuple(index), cid_shape).astype(np.int64)


def mask_coefficients(out, C, CID, mask=None, background_weight=None):
    """Masked coefficients of `C (..., Nf, Nt)` into `out` (same shape and dtype), one numba pass.

    Arguments:
        out: preallocated output, the coefficients' shape and dtype.
        C: complex coefficients `(..., Nf, Nt)`.
        CID: cluster-ID map `(..., Nf, Nt)` with the coefficients' trace shape, or size 1 on the
            axes of an aggregated clustering.
        mask: boolean trim mask with the coefficients' shape, or None (aggregated mask already in CID).
        background_weight: weight of the coefficients outside the clusters; None or 0 drops them.
    """
    trace_shape = C.shape[:-2]
    C3 = C.reshape((-1,) + C.shape[-2:])
    out3 = out.reshape(C3.shape)
    assert np.shares_memory(out3, out), "out must be C-contiguous"
    CID3 = CID.reshape((-1,) + CID.shape[-2:])
    use_mask = mask is not None
    mask3 = mask.reshape(C3.shape) if use_mask else np.ones((1, 1, 1), np.bool_)
    weight = float(background_weight) if background_weight is not None else 0.0
    _mask_coefficients(out3, C3, CID3, mask3, use_mask, weight, _map_of_trace(trace_shape, CID.shape[:-2]))
    return out


def masked_inverse(operator, C, CID, mask=None, background_weight=None, block_traces=None):
    """`operator.inverse` of the masked coefficients, in blocks of traces with a reused buffer.

    Arguments:
        operator: object with `inverse(C (M, Nf, Nt)) -> (M, N)` and `inverse_work_bytes(Nf, Nt, N)`
            (STFT or CWT operator).
        C, CID, mask, background_weight: as in `mask_coefficients`.
        block_traces: traces per block; by default `inverse_block_traces` of the masked block plus
            the operator's transient bytes against the memory available to CATS now.

    Returns:
        signal `(..., N)` in the dtype the operator's inverse returns.
    """
    trace_shape = C.shape[:-2]
    C3 = C.reshape((-1,) + C.shape[-2:])
    CID3 = CID.reshape((-1,) + CID.shape[-2:])
    n_traces = C3.shape[0]
    if block_traces is None:
        n_samples = operator.inverse_time_samples(C3.shape[-1]) if hasattr(operator, "inverse_time_samples") else C3.shape[-1]
        block_traces = inverse_block_traces(C3.nbytes // max(n_traces, 1),
                                            operator.inverse_work_bytes(C3.shape[-2], C3.shape[-1], n_samples), n_traces)
    block_traces = max(1, min(int(block_traces), n_traces))
    map_of_trace = _map_of_trace(trace_shape, CID.shape[:-2])
    use_mask = mask is not None
    mask3 = mask.reshape(C3.shape) if use_mask else np.ones((1, 1, 1), np.bool_)
    weight = float(background_weight) if background_weight is not None else 0.0

    buffer = np.empty((block_traces,) + C3.shape[1:], dtype=C.dtype)
    out = None
    for start in range(0, max(n_traces, 1), block_traces):  # a batch without traces: one empty block gives the shape
        stop = min(start + block_traces, n_traces)
        block = buffer[:stop - start]
        _mask_coefficients(block, C3[start:stop], CID3, mask3[start:stop] if use_mask else mask3,
                           use_mask, weight, map_of_trace[start:stop])
        signal = operator.inverse(block)
        if out is None:
            out = np.empty((n_traces, signal.shape[-1]), dtype=signal.dtype)
        out[start:stop] = signal
    return out.reshape(trace_shape + (out.shape[-1],))
