"""Map the codec grid to native Qwen vision rows, preserving its original rotary positions."""
import logging

import torch
from torch.nn import functional as F
from comfy.text_encoders.minimax import token_tags_from_embeds_info
from .vendor.codec_gazer import frame_groups

LOG = logging.getLogger(__name__)


def vision_blocks(keep, frame_count):
    if frame_count == 1:
        return [keep[0]]
    starts = frame_groups(frame_count)
    if len(starts) != len(keep):
        raise ValueError("CodecOPSD video mask does not match H3's 17-frame VAE cadence")
    samples = list(range(0, frame_count, 12))  # native H3 presents 24 fps video to Qwen at 2 fps
    result = []
    first = 0
    for b in range(0, len(samples), 2):
        last = samples[min(b + 1, len(samples) - 1)]
        selected = [i for i, start in enumerate(starts)
                    if start <= last and (i + 1 == len(starts) or starts[i + 1] > first)]
        result.append(keep[selected].any(dim=0))
        first = last + 1
    return result


def prune_qwen(model, original, blocks, record):
    def forward(input_ids, attention_mask=None, embeds=None, num_tokens=None, embeds_info=(), **kwargs):
        images = sorted((e for e in embeds_info if e.get("type") == "image"), key=lambda e: e["index"])
        if not images:
            return original(input_ids, attention_mask, embeds=embeds, num_tokens=num_tokens,
                            embeds_info=embeds_info, **kwargs)
        if len(images) != len(blocks) or embeds.shape[0] != 1:
            raise ValueError("CodecOPSD expects one native MiniMax Qwen presentation with matching vision blocks")
        positions, vision, deepstack = model.build_image_inputs(embeds, embeds_info)
        rows = torch.ones(embeds.shape[1], dtype=torch.bool)
        for entry, mask in zip(images, blocks):
            t, h, w = entry["extra"]["grid"].reshape(-1).tolist()
            reduced = F.adaptive_max_pool2d(mask[None].float(), (h//2, w//2)).bool().flatten()
            if t != 1 or reduced.numel() != entry["size"]:
                raise ValueError("CodecOPSD Qwen vision block shape mismatch")
            start = entry["index"]
            rows[start:start + entry["size"]] = reduced
        record[:] = [rows]
        vision_total = sum(e["size"] for e in images)
        vision_kept = sum(int(rows[e["index"]:e["index"] + e["size"]].sum()) for e in images)
        LOG.info("CodecOPSD Qwen: keeping %d/%d vision tokens, %.0f%% culled; text encoder input %d -> %d tokens",
                 vision_kept, vision_total, 100 * (1 - vision_kept / vision_total), len(rows), int(rows.sum()))
        selected = rows.to(embeds.device)
        visual_selected = selected[vision[0]]
        tags = token_tags_from_embeds_info(len(rows), embeds_info)[rows]
        result = original(input_ids, None if attention_mask is None else attention_mask[..., selected],
                          embeds=embeds[:, selected], num_tokens=[int(rows[:n].sum()) for n in num_tokens] if num_tokens else None,
                          embeds_info=[], position_ids=positions[..., selected], visual_pos_masks=vision[:, selected],
                          deepstack_embeds=[d[visual_selected] for d in deepstack], **kwargs)
        model.last_token_tags = tags
        return result
    return forward

