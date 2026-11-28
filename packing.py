"""Build a compact version of Comfy's native H3 layout before the transformer runs."""
import logging
from copy import copy
from contextvars import ContextVar
from functools import lru_cache

import torch
from comfy.ldm.minimax.model import PackedLayout

MASK = "codecopsd_visual_keep"
TEXT = "codecopsd_text_keep"
ROW_INDEX = "codecopsd_cond_indices"
ACTIVE_REFS = ContextVar("codecopsd_reference_spans", default=())
LOG = logging.getLogger(__name__)


def compact_layout(full, masks, text_keep):
    keep = torch.ones(full.seq_len, dtype=torch.bool)
    spans = []
    visual = iter(masks)
    segments = []
    cursor = 0
    for start, end, kind in full.segments:
        n = end - start
        if kind == "ref_img":
            mask = next(visual).reshape(-1)
            if mask.numel() != n or not mask.any():
                raise ValueError("CodecOPSD reference mask does not match the packed reference grid")
            keep[start:end] = mask
            n = int(mask.sum())
            if spans and spans[-1][1] == cursor:
                spans[-1] = (spans[-1][0], cursor + n)
            else:
                spans.append((cursor, cursor + n))
        segments.append((cursor, cursor + n, kind))
        cursor += n
    if next(visual, None) is not None:
        raise ValueError("CodecOPSD found more visual masks than H3 references")

    layout = copy(full)
    layout.seq_len = cursor
    layout.segments = segments
    layout.position_ids = full.position_ids[keep]
    if text_keep is not None:
        # H3 constructed the native layout from the already-shortened Qwen sequence.
        # Restore the original text indices and the full presentation's media clock.
        text_len = full.signature[0]
        indices = text_keep.nonzero().flatten()
        if indices.numel() != text_len:
            raise ValueError("CodecOPSD text mask disagrees with the Qwen conditioning length")
        layout.position_ids[:text_len, 0] = indices.to(layout.position_ids.dtype)
        layout.position_ids[text_len:, 0] += text_keep.numel() - text_len

    remap = keep.long().cumsum(0) - 1
    visual_keep = keep[full.img_pos]
    layout.img_pos = remap[full.img_pos[visual_keep]]
    layout.img_update = full.img_update[visual_keep]
    layout.audio_pos = remap[full.audio_pos]
    # Includes any keyframes before the first reference.
    cond_indices = visual_keep[~full.img_update].nonzero().flatten()
    # Cached per sampling run, so this prints once per layout rather than every step.
    ref_full = sum(end - start for start, end, kind in full.segments if kind == "ref_img")
    ref_kept = sum(end - start for start, end, kind in segments if kind == "ref_img")
    LOG.info("CodecOPSD sampling: %d -> %d tokens per step (%.0f%% shorter); reference tokens %d -> %d",
             full.seq_len, cursor, 100 * (1 - cursor / full.seq_len), ref_full, ref_kept)
    return layout, cond_indices, tuple(spans)


def filtered_rows(original):
    def rows(payload, device):
        dense = original(payload, device)
        indices = payload.get(ROW_INDEX)
        return dense if indices is None else dense.index_select(0, indices.to(device))
    return rows


class SparseForward:
    def __init__(self):
        self.cached = lru_cache(maxsize=4)(compact_layout)

    def __call__(self, executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        payload = minimax_payload or {}
        refs = payload.get("refs") or ()
        visual = [r for r in refs if r["kind"] in ("image", "video", "video_audio")]
        if not any(MASK in r for r in visual):
            return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)
        if not all(MASK in r for r in visual):
            raise ValueError("CodecOPSD requires masks for every visual reference in this conditioning")
        v, a = x
        signature = (context.shape[1], v.shape[2], (v.shape[3]+1)//2*2, (v.shape[4]+1)//2*2, a.shape[-1])
        full = payload.get("layout")
        if full is None or full.signature != signature:
            full = PackedLayout(*signature, keyframes=payload.get("keyframes"), refs=refs)
        layout, indices, spans = self.cached(full, tuple(r[MASK] for r in visual), visual[0].get(TEXT))
        token = ACTIVE_REFS.set(spans)
        try:
            return executor(x, timestep, context, transformer_options,
                            minimax_payload={**payload, "layout": layout, ROW_INDEX: indices}, **kwargs)
        finally:
            ACTIVE_REFS.reset(token)

