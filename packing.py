"""Build a compact version of Comfy's native H3 layout before the transformer runs."""
import logging
from copy import copy
from contextvars import ContextVar
from functools import lru_cache

import torch
from comfy.ldm.minimax.model import PackedLayout

MASK = "codecopsd_visual_keep"
TEXT = "codecopsd_text_keep"
GUIDE_ADAPTER = "codecopsd_guide_adapter"
ROW_INDEX = "codecopsd_cond_indices"
ACTIVE_REFS = ContextVar("codecopsd_reference_spans", default=())
LOG = logging.getLogger(__name__)


def compact_layout(full, masks, text_keep, guides=()):
    """`masks`: one per reference picture or video, or empty to keep references dense.
    `guides`: per video guide (Add Guide keyframe), None to keep it dense or (mask, adapt)."""
    keep = torch.ones(full.seq_len, dtype=torch.bool)
    spans = []
    visual = iter(masks)
    anchored = iter(guides)
    segments = []
    cursor = 0
    for start, end, kind in full.segments:
        n = end - start
        mask, adapt = None, False
        if kind == "ref_img" and masks:
            mask, adapt = next(visual, None), True
            if mask is None:
                raise ValueError("CodecOPSD found fewer visual masks than H3 references")
        elif kind == "cond":
            mask, adapt = next(anchored, None) or (None, False)
        if mask is not None:
            mask = mask.reshape(-1)
            if mask.numel() != n or not mask.any():
                raise ValueError(f"CodecOPSD mask does not match the packed {'guide' if kind == 'cond' else 'reference'} grid")
            keep[start:end] = mask
            n = int(mask.sum())
            if adapt:
                if spans and spans[-1][1] == cursor:
                    spans[-1] = (spans[-1][0], cursor + n)
                else:
                    spans.append((cursor, cursor + n))
        segments.append((cursor, cursor + n, kind))
        cursor += n
    if next(visual, None) is not None:
        raise ValueError("CodecOPSD found more visual masks than H3 references")
    if sum(kind == "cond" for _, _, kind in full.segments) != len(guides):
        raise ValueError("CodecOPSD guide masks do not match H3's video guides")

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
    # Condition rows in H3's order: video guides, then references.
    cond_indices = visual_keep[~full.img_update].nonzero().flatten()
    # Cached per sampling run, so this prints once per layout rather than every step.
    counts = {}
    for segs in (full.segments, segments):
        for kind in ("ref_img", "cond"):
            counts.setdefault(kind, []).append(sum(e - s for s, e, k in segs if k == kind))
    details = "".join(f"; {name} tokens {counts[kind][0]} -> {counts[kind][1]}"
                      for kind, name in (("ref_img", "reference"), ("cond", "guide")) if counts[kind][0])
    LOG.info("CodecOPSD sampling: %d -> %d tokens per step (%.0f%% shorter)%s",
             full.seq_len, cursor, 100 * (1 - cursor / full.seq_len), details)
    return layout, cond_indices, tuple(spans)


def filtered_rows(original):
    def rows(payload, device):
        dense = original(payload, device)
        indices = payload.get(ROW_INDEX)
        return dense if indices is None else dense.index_select(0, indices.to(device))
    return rows


class SparseForward:
    def __init__(self, settings=None):
        self.settings = settings  # (adapter name, strength) this patch was made with
        self.cached = lru_cache(maxsize=4)(compact_layout)

    def __call__(self, executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        payload = minimax_payload or {}
        refs = payload.get("refs") or ()
        visual = [r for r in refs if r["kind"] in ("image", "video", "video_audio")]
        # Context windows rebuild cropped guides without masks, so those windows keep their guides dense.
        guides = tuple((k[MASK], bool(k.get(GUIDE_ADAPTER))) if MASK in k else None
                       for k in payload.get("keyframes") or () if k.get("latent") is not None)
        masked = [MASK in r for r in visual]
        if not any(masked) and not any(guides):
            return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)
        if any(masked) and not all(masked):
            raise ValueError("CodecOPSD requires masks for every visual reference in this conditioning")
        masks = tuple(r[MASK] for r in visual) if any(masked) else ()
        text = visual[0].get(TEXT) if masks else None
        v, a = x
        signature = (context.shape[1], v.shape[2], (v.shape[3]+1)//2*2, (v.shape[4]+1)//2*2, a.shape[-1])
        full = payload.get("layout")
        if full is None or full.signature != signature:
            full = PackedLayout(*signature, keyframes=payload.get("keyframes"), refs=refs)
        layout, indices, spans = self.cached(full, masks, text, guides)
        token = ACTIVE_REFS.set(spans)
        try:
            return executor(x, timestep, context, transformer_options,
                            minimax_payload={**payload, "layout": layout, ROW_INDEX: indices}, **kwargs)
        finally:
            ACTIVE_REFS.reset(token)
