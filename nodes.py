import logging

import folder_paths
import torch
from comfy.ldm.minimax.model import MiniMaxH3Model
from comfy.patcher_extension import WrappersMP
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide, MiniMaxH3ReferenceToVideo

from .adapter import attach_adapter
from .packing import GUIDE_ADAPTER, MASK, TEXT, SparseForward, filtered_rows
from .vision import prune_qwen as qwen_pruning_forward, vision_blocks

LOG = logging.getLogger(__name__)
NONE = "(pruning only)"
CATEGORY = "conditioning/MiniMax H3/CodecOPSD"


def adapter_input():
    choices = [n for n in folder_paths.get_filename_list("loras") if n.lower().endswith(".safetensors")]
    return io.Combo.Input("adapter", options=[NONE, *choices],
                          tooltip="Select codecopsd_minimax_h3_ref2va.safetensors for the trained student.")


def patch_model(model, adapter, strength):
    """Patch once; a MODEL already patched by another CodecOPSD node passes through if its settings match."""
    settings = (adapter, strength) if adapter != NONE and strength else (NONE, 0)
    existing = model.get_wrappers(WrappersMP.DIFFUSION_MODEL, "codecopsd_h3")
    if existing:
        if any(getattr(w, "settings", None) != settings for w in existing):
            raise ValueError("This MODEL is already patched by another CodecOPSD node with a different adapter "
                             "or strength. Use the same adapter settings on both nodes.")
        return model
    dit = model.get_model_object("diffusion_model")
    if not isinstance(dit, MiniMaxH3Model):
        raise ValueError("CodecOPSD needs ComfyUI's native MiniMax H3 model")
    key = "diffusion_model._cond_video_rows"
    patched = model.clone()
    patched.add_object_patch(key, filtered_rows(patched.get_model_object(key)))
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "codecopsd_h3", SparseForward(settings))
    if settings[0] != NONE:
        attach_adapter(patched, folder_paths.get_full_path_or_raise("loras", adapter), strength)
    return patched


class ReferenceEncoder:
    """Observe precisely the resized and trimmed frames the native node sends to its video VAE."""
    def __init__(self, vae, drop, prune_vision, label="reference", pictures="prune"):
        self.vae = vae
        self.drop = drop
        self.prune_vision = prune_vision
        self.label = label
        self.pictures = pictures  # "prune", "keep" (all-kept mask) or "native" (no mask)
        self.masks = []
        self.blocks = []
        self.latents = []

    def encode(self, pixels):
        from .vendor.codec_gazer import gaze
        frames = pixels.shape[0]
        if frames == 1 and self.pictures != "prune":
            latent = self.vae.encode(pixels)
            if self.pictures == "keep":
                keep = torch.ones((latent.shape[2], latent.shape[3] // 2, latent.shape[4] // 2), dtype=torch.bool)
                self.masks.append(keep)
                self.latents.append(latent)
                if self.prune_vision:
                    self.blocks.append(keep[0])
                LOG.info("CodecOPSD %s %d (picture): keeping all %d DiT tokens, pruning off for pictures",
                         self.label, len(self.masks), keep.numel())
            return latent
        rgb = torch.empty((frames, 3, *pixels.shape[1:3]), dtype=torch.uint8, device="cpu")
        for offset in range(0, frames, 8):
            chunk = pixels[offset:offset + 8].detach().movedim(-1, 1).float()
            normalized = chunk.mul(2).sub_(1).clamp_(-1, 1)
            rgb[offset:offset + len(chunk)].copy_(normalized.add_(1).mul_(127.5).round_())
        result = gaze(rgb[0] if frames == 1 else rgb, drop=self.drop, vlm=self.prune_vision)
        del rgb, normalized, chunk
        latent = self.vae.encode(pixels)
        expected = (latent.shape[2], latent.shape[3] // 2, latent.shape[4] // 2)
        if tuple(result.keep.shape) != expected:
            raise ValueError(f"Codec grid {tuple(result.keep.shape)} disagrees with H3 latent grid {expected}")
        self.masks.append(result.keep)
        self.latents.append(latent)
        if self.prune_vision:
            self.blocks.extend(vision_blocks(result.vlm_keep, frames))
        kept, total = int(result.keep.sum()), result.keep.numel()
        LOG.info("CodecOPSD %s %d (%s): keeping %d/%d DiT tokens, %.0f%% culled", self.label, len(self.masks),
                 "picture" if frames == 1 else f"video, {frames} frames", kept, total, 100 * (1 - kept / total))
        return latent


class CodecOPSDReference(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        schema = MiniMaxH3ReferenceToVideo.define_schema()
        schema.node_id = "CodecOPSDH3Reference"
        schema.display_name = "H3 CodecOPSD Reference to Video"
        schema.category = CATEGORY
        schema.description = "Prepare codec-pruned Ref2VA references once for native H3 or both stages of SelfLift."
        schema.inputs = [io.Model.Input("model"), *schema.inputs, adapter_input(),
                         io.Float.Input("adapter_strength", default=1.0, min=0.0, max=2.0, step=0.05),
                         io.Float.Input("video_drop", default=0.70, min=0.01, max=0.99, step=0.01,
                                        tooltip="Requested fraction of video reference tokens to drop. Pictures use codec thresholds."),
                         io.Boolean.Input("prune_qwen", default=True),
                         io.Boolean.Input("enabled", default=True, tooltip="Turn off for a native H3 baseline."),
                         io.Boolean.Input("prune_images", default=True,
                                          tooltip="Off keeps every token of picture references, for the DiT and Qwen. Videos are still pruned.")]
        schema.outputs = [io.Model.Output(display_name="model"), *schema.outputs]
        return schema

    @classmethod
    def execute(cls, model, clip, adapter, adapter_strength, video_drop, prune_qwen, enabled, vae=None,
                prune_images=True, **inputs):
        if not enabled:
            positive, latent = MiniMaxH3ReferenceToVideo.execute(clip=clip, vae=vae, **inputs).result
            return io.NodeOutput(model, positive, latent)
        if vae is None:
            raise ValueError("Connect the H3 video VAE to encode the visual references")
        if not any(v is not None for key in ("ref_images", "ref_videos") for v in (inputs.get(key) or {}).values()):
            raise ValueError("Connect at least one image or video reference, or turn enabled off")
        patched = patch_model(model, adapter, adapter_strength)
        encoder = ReferenceEncoder(vae, video_drop, prune_qwen, pictures="prune" if prune_images else "keep")
        text_record = []
        if prune_qwen:
            clip = clip.clone()
            key = "qwen3vl_32b.transformer"
            try:
                qwen = clip.patcher.get_model_object(key)
            except AttributeError as exc:
                raise ValueError("Qwen pruning needs the native MiniMax H3 CLIP. Disable prune_qwen for other encoders.") from exc
            forward = clip.patcher.get_model_object(key + ".forward")
            clip.patcher.add_object_patch(key + ".forward", qwen_pruning_forward(qwen, forward, encoder.blocks, text_record))
        positive, latent = MiniMaxH3ReferenceToVideo.execute(clip=clip, vae=encoder, **inputs).result
        if prune_qwen and not text_record:
            raise ValueError("The text encoder skipped the CodecOPSD Qwen patch. Use native H3 CLIP or disable prune_qwen.")
        sparse = []
        for tensor, meta in positive:
            masks = iter(encoder.masks)
            refs = []
            for ref in meta["minimax_refs"]:
                if ref["kind"] in ("image", "video", "video_audio"):
                    ref = {**ref, MASK: next(masks)}
                    if text_record:
                        if int(text_record[0].sum()) != tensor.shape[1]:
                            raise ValueError("Pruned text length differs from the returned conditioning")
                        ref[TEXT] = text_record[0]
                refs.append(ref)
            if next(masks, None) is not None:
                raise ValueError("Visual reference count differs from H3's encoded references")
            sparse.append([tensor, {**meta, "minimax_refs": refs}])
        return io.NodeOutput(patched, sparse, latent)


class CodecOPSDAddGuide(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        schema = MiniMaxH3AddGuide.define_schema()
        schema.node_id = "CodecOPSDH3AddGuide"
        schema.display_name = "H3 CodecOPSD Add Guide (experimental)"
        schema.category = CATEGORY
        schema.description = ("Native Add Guide with codec pruning of a video guide's tokens. Experimental: the adapter "
                              "was trained on Ref2VA references, not guides. Single-image and audio guides stay dense.")
        schema.inputs = [io.Model.Input("model"), *schema.inputs, adapter_input(),
                         io.Float.Input("adapter_strength", default=1.0, min=0.0, max=2.0, step=0.05),
                         io.Float.Input("video_drop", default=0.70, min=0.01, max=0.99, step=0.01,
                                        tooltip="Requested fraction of the guide clip's tokens to drop."),
                         io.Boolean.Input("adapter_on_guide", default=False,
                                          tooltip="Also run the adapter on this guide's kept tokens. Untrained for guides: compare both."),
                         io.Boolean.Input("enabled", default=True, tooltip="Turn off for the native Add Guide.")]
        schema.outputs = [io.Model.Output(display_name="model"), *schema.outputs]
        return schema

    @classmethod
    def execute(cls, model, positive, adapter, adapter_strength, video_drop, adapter_on_guide, enabled,
                vae=None, image=None, **inputs):
        native = dict(positive=positive, vae=vae, image=image, **inputs)
        if not enabled or image is None or vae is None:
            return io.NodeOutput(model, *MiniMaxH3AddGuide.execute(**native).result)
        encoder = ReferenceEncoder(vae, video_drop, False, label="guide", pictures="native")
        (guided,) = MiniMaxH3AddGuide.execute(**dict(native, vae=encoder)).result
        if not encoder.masks:
            LOG.info("CodecOPSD guide: single-image guides stay dense")
            return io.NodeOutput(model, guided)
        patched = patch_model(model, adapter, adapter_strength)
        mask, latent = encoder.masks[0], encoder.latents[0]
        sparse = []
        for tensor, meta in guided:
            keyframes = list(meta["minimax_keyframes"])
            if keyframes[-1].get("latent") is not latent:
                raise ValueError("Native Add Guide did not append the encoded guide last")
            keyframes[-1] = {**keyframes[-1], MASK: mask, GUIDE_ADAPTER: adapter_on_guide}
            sparse.append([tensor, {**meta, "minimax_keyframes": keyframes}])
        return io.NodeOutput(patched, sparse)


class CodecOPSDModel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="CodecOPSDH3Model", display_name="H3 CodecOPSD Patch Additional Model", category=CATEGORY,
                         description="Apply the same settings to a separate SelfLift model_hires checkpoint.",
                         inputs=[io.Model.Input("model"), adapter_input(),
                                 io.Float.Input("adapter_strength", default=1.0, min=0.0, max=2.0, step=0.05)],
                         outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, model, adapter, adapter_strength):
        return io.NodeOutput(patch_model(model, adapter, adapter_strength))

