"""Route the published Diffusers adapter to the native, fused H3 projections."""
import math
from functools import partial

from safetensors import safe_open
import torch
from torch.nn import functional as F
from .packing import ACTIVE_REFS

TARGETS = {
    "attn.to_q": ("attn.qkv_proj", 0),
    "attn.to_k": ("attn.qkv_proj", 1),
    "attn.to_v": ("attn.qkv_proj", 2),
    "attn.to_out.0": ("attn.out_proj", None),
    "ff.net.0.proj": ("mlp.fc1", None),
    "ff.net.2": ("mlp.fc2", None),
}


def adapted_forward(original, factors):
    def forward(x, *args, **kwargs):
        out = original(x, *args, **kwargs)
        spans = ACTIVE_REFS.get()
        if not spans:
            return out
        for down, up, scale, columns in factors:
            a = down.to(device=x.device, dtype=x.dtype)
            b = up.to(device=x.device, dtype=x.dtype)
            for start, stop in spans:
                delta = F.linear(F.linear(x[start:stop], a), b)
                out[start:stop, columns].add_(delta, alpha=scale)
        return out
    return forward


def mlp_forward(mlp, original, x):
    if not ACTIVE_REFS.get():
        return original(x)
    # The fused base path can bypass fc2.forward on CUDA. Route through both
    # projections so each reference-only update runs even with quantized weights.
    gate, value = mlp.fc1(x).chunk(2, dim=-1)
    return mlp.fc2(F.silu(gate) * value)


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
            for module, factors in layers.items():
                key = f"{root}.{i}.{module}.forward"
                patcher.add_object_patch(key, adapted_forward(patcher.get_model_object(key), factors))
            if "mlp.fc2" in layers:
                key = f"{root}.{i}.mlp.forward"
                patcher.add_object_patch(key, partial(mlp_forward, block.mlp, patcher.get_model_object(key)))
        if expected != set(weights.keys()):
            raise ValueError("Unexpected tensors in the CodecOPSD adapter")

