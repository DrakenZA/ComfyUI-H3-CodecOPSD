"""Route the published Diffusers adapter to the native, fused H3 projections."""
import logging
import math
import os
from functools import partial

import comfy.ops
from safetensors import safe_open
import torch
from torch.nn import functional as F
from .packing import ACTIVE_REFS

LOG = logging.getLogger(__name__)

TARGETS = {
    "attn.to_q": ("attn.qkv_proj", 0),
    "attn.to_k": ("attn.qkv_proj", 1),
    "attn.to_v": ("attn.qkv_proj", 2),
    "attn.to_out.0": ("attn.out_proj", None),
    "ff.net.0.proj": ("mlp.fc1", None),
    "ff.net.2": ("mlp.fc2", None),
}


def add_deltas(out, inputs, factors):
    """Add each LoRA update to `out` rows; `inputs` pairs a (start, stop) span with that span's input rows."""
    for down, up, scale, columns in factors:
        for (start, stop), rows in inputs:
            a = down.to(device=rows.device, dtype=rows.dtype)
            b = up.to(device=rows.device, dtype=rows.dtype)
            out[start:stop, columns].add_(F.linear(F.linear(rows, a), b), alpha=scale)


def adapted_forward(original, factors):
    def forward(x, *args, **kwargs):
        out = original(x, *args, **kwargs)
        spans = ACTIVE_REFS.get()
        if spans:
            add_deltas(out, [(span, x[span[0]:span[1]]) for span in spans], factors)
        return out
    return forward


def mlp_forward(mlp, original, fc2_factors, x):
    spans = ACTIVE_REFS.get()
    if not spans:
        return original(x)
    # Native H3's MLP.forward, keeping its fused SwiGLU + fc2 kernel for every row. That kernel can bypass
    # fc2.forward, so the fc2 update is added here instead, from the activations of the reference rows only.
    hidden = mlp.fc1(x)
    acts = []
    for start, stop in spans:
        gate, value = hidden[start:stop].chunk(2, dim=-1)
        acts.append(((start, stop), F.silu(gate) * value))
    out = comfy.ops.linear_input_act(mlp.fc2, hidden, "swiglu")
    add_deltas(out, acts, fc2_factors)
    return out


def attach_adapter(patcher, path, strength):
    root = "diffusion_model.blocks"
    blocks = patcher.get_model_object("diffusion_model").blocks
    if len(blocks) != 50:
        raise ValueError("The published Ref2VA adapter requires the native 50-block H3 model")
    expected = set()
    with safe_open(path, framework="pt", device="cpu") as weights:
        meta = weights.metadata() or {}
        if meta.get("gazer") != "codec" or meta.get("model", "ref2va") != "ref2va":
            raise ValueError("Select the released CodecOPSD H3 Ref2VA condition adapter")
        alpha = float(meta["lora_alpha"])
        if not math.isfinite(alpha):
            raise ValueError("Invalid CodecOPSD LoRA alpha")
        for i, block in enumerate(blocks):
            layers = {}
            targets = ("attn.to_k", "attn.to_v") if i == len(blocks)-1 else TARGETS
            for target in targets:
                module, third = TARGETS[target]
                name = f"transformer_blocks.{i}.{target}"
                keys = [name + f".lora_{letter}.weight" for letter in ("A", "B")]
                expected.update(keys)
                down, up = (weights.get_tensor(k) for k in keys)
                linear = block.get_submodule(module)
                width = linear.out_features if third is None else linear.out_features // 3
                if down.ndim != 2 or down.shape[1] != linear.in_features or up.shape != (width, down.shape[0]):
                    raise ValueError(f"Adapter shapes do not match native block {i}, {module}")
                if target == "ff.net.0.proj":
                    # Diffusers stores [value, gate]. Native H3 stores [gate, value].
                    value, gate = up.chunk(2)
                    up = torch.cat((gate, value))
                columns = slice(None) if third is None else slice(third * width, (third + 1) * width)
                layers.setdefault(module, []).append((down, up, strength * alpha / down.shape[0], columns))
            fc2_factors = layers.pop("mlp.fc2", None)
            for module, factors in layers.items():
                key = f"{root}.{i}.{module}.forward"
                patcher.add_object_patch(key, adapted_forward(patcher.get_model_object(key), factors))
            if fc2_factors:
                key = f"{root}.{i}.mlp.forward"
                patcher.add_object_patch(key, partial(mlp_forward, block.mlp, patcher.get_model_object(key), fc2_factors))
        if expected != set(weights.keys()):
            raise ValueError("Unexpected tensors in the CodecOPSD adapter")
    LOG.info("CodecOPSD adapter %s loaded at strength %g (%d blocks)", os.path.basename(path), strength, len(blocks))

