"""Run from the node package with COMFYUI_ROOT set if installed outside custom_nodes."""
import asyncio
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("COMFYUI_ROOT", str(ROOT.parent.parent)))
sys.argv.append("--cpu")
import comfy.options
comfy.options.enable_args_parsing()
from comfy.cli_args import args
args.cpu = True

import torch
import comfy.ops
from comfy.nested_tensor import NestedTensor
from comfy.model_patcher import ModelPatcher
from comfy.ldm.minimax.model import MLP, MiniMaxH3Model, PackedLayout
from safetensors.torch import save_file
from tempfile import TemporaryDirectory

spec = importlib.util.spec_from_file_location("codecopsd_test_package", ROOT / "__init__.py",
                                               submodule_search_locations=[str(ROOT)])
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
spec.loader.exec_module(package)
from codecopsd_test_package import packing, adapter, nodes, vision


def tiny_h3():
    torch.manual_seed(7)
    dit = MiniMaxH3Model(hidden_size=16,num_layers=2,token_refiner_num_layers=0,
                         num_attention_heads=2,attention_head_dim=8,ffn_hidden_size=32,
                         timestep_input_dim=8,time_embed_hidden_size=16,time_embed_dim=8,
                         rope_inv_freq_len=1, dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast)
    with torch.no_grad():
        for param in dit.parameters():
            param.normal_(std=.04)
        dit.rope.inv_freq.fill_(1.)
    dit.requires_grad_(False)
    holder = torch.nn.Module()
    holder.diffusion_model = dit
    cpu = torch.device("cpu")
    return dit, ModelPatcher(holder, cpu, cpu)


class FakeVAE:
    def encode(self, pixels):
        f, h, w, _ = pixels.shape
        return torch.zeros(1,24,1 if f == 1 else 2,h//16,w//16)


def fake_gaze(calls):
    def gaze(rgb, **kwargs):
        calls.append((rgb.dtype,tuple(rgb.shape)))
        mask = torch.ones(1 if rgb.ndim==3 else 2,2,2,dtype=torch.bool)
        mask[:,0,1] = False
        return SimpleNamespace(keep=mask,vlm_keep=None)
    return gaze


class CPUChecks(unittest.TestCase):
    def test_registration(self):
        ext = asyncio.run(package.comfy_entrypoint())
        classes = asyncio.run(ext.get_node_list())
        for node in classes:
            self.assertTrue(node.GET_SCHEMA().node_id)
        self.assertEqual(len(classes), 3)

    def test_qwen_positions_and_features(self):
        mask = torch.tensor([[True, False], [False, True]])
        entries = [{"type":"image", "index":2, "size":4, "extra":{"grid":torch.tensor([[1,4,4]])}}]
        visual = torch.tensor([[False,False,True,True,True,True,False]])
        positions = torch.arange(21).reshape(3,7)
        features = torch.arange(8).reshape(4,2)
        qwen = SimpleNamespace(build_image_inputs=lambda *args:(positions,visual,[features]))
        captures = {}
        def original(ids, att, **kw):
            captures.update(kw)
            return kw["embeds"]
        record = []
        func = vision.prune_qwen(qwen, original, [mask], record)
        emb = torch.zeros(1,7,3)
        self.assertEqual(func(None, embeds=emb, num_tokens=[7], embeds_info=entries).shape[1], 5)
        torch.testing.assert_close(captures["position_ids"], positions[:, [0,1,2,5,6]])
        torch.testing.assert_close(captures["deepstack_embeds"][0], features[[0,3]])
        self.assertEqual(qwen.last_token_tags.tolist(), [1,0,0,0,0])
        self.assertEqual(record[0].sum(), 5)

    def test_native_reference_node_wiring(self):
        # Native sizing, trimming, conditioning and output routing with tiny encoder doubles.
        VAE = FakeVAE
        class Clip:
            def tokenize(self, prompt, minimax_ref_items):
                return prompt
            def encode_from_tokens_scheduled(self, tokens):
                return [[torch.zeros(1,4,16),{}]]
        calls = []
        gaze = fake_gaze(calls)
        args = dict(model=object(),clip=Clip(),vae=VAE(),adapter=nodes.NONE,adapter_strength=1.,
                    video_drop=.7,prune_qwen=False,prompt="test",width=64,height=64,length=22,
                    ref_images={"ref_image_1":torch.rand(1,64,64,3)},
                    ref_videos={"ref_video_1":torch.rand(8,64,64,3)})
        with patch.object(nodes,"patch_model",return_value="patched"), patch(
                "codecopsd_test_package.vendor.codec_gazer.gaze",gaze):
            model, cond, latent = nodes.CodecOPSDReference.execute(enabled=True,**args).result
            self.assertEqual(model,"patched")
            refs = cond[0][1]["minimax_refs"]
            self.assertEqual([r[packing.MASK].shape[0] for r in refs],[1,2])
            model, baseline, _ = nodes.CodecOPSDReference.execute(enabled=False,**args).result
            self.assertIs(model,args["model"])
            self.assertNotIn(packing.MASK, baseline[0][1]["minimax_refs"][0])
            self.assertEqual(calls,[(torch.uint8,(3,64,64)),(torch.uint8,(5,3,64,64))])
            # prune_images off: the picture keeps every token without a codec pass; the video is still pruned.
            _, kept, _ = nodes.CodecOPSDReference.execute(enabled=True,prune_images=False,**args).result
            picture, video = (r[packing.MASK] for r in kept[0][1]["minimax_refs"])
            self.assertTrue(picture.all())
            self.assertEqual(tuple(picture.shape),(1,2,2))
            self.assertFalse(video.all())
            self.assertEqual(calls[2:],[(torch.uint8,(5,3,64,64))])

        # prune_qwen on: the Qwen forward patch is installed (this fake CLIP never calls it, so the node
        # must stop with its own "skipped" error rather than fail while building the patch).
        class Patcher:
            def __init__(self):
                self.patches = {}
            def get_model_object(self, key):
                return object() if key.endswith("transformer") else (lambda *a, **k: None)
            def add_object_patch(self, key, value):
                self.patches[key] = value
        class QwenClip(Clip):
            patcher = Patcher()
            def clone(self):
                return self
        def gaze_vlm(rgb, **kwargs):
            result = gaze(rgb, **kwargs)
            return SimpleNamespace(keep=result.keep, vlm_keep=result.keep)
        clip = QwenClip()
        with patch.object(nodes,"patch_model",return_value="patched"), patch(
                "codecopsd_test_package.vendor.codec_gazer.gaze",gaze_vlm):
            with self.assertRaisesRegex(ValueError,"skipped the CodecOPSD Qwen patch"):
                nodes.CodecOPSDReference.execute(enabled=True,**dict(args,clip=clip,prune_qwen=True))
        self.assertTrue(callable(clip.patcher.patches["qwen3vl_32b.transformer.forward"]))

    def test_guide_node_wiring(self):
        calls = []
        video = torch.zeros(1,24,7,4,4)  # 22 pixel frames at 64x64
        latent = {"samples": NestedTensor([video, torch.zeros(1,32,2,37)])}
        args = dict(model=object(),positive=[[torch.zeros(1,4,16),{}]],latent=latent,frame_idx=0,vae=FakeVAE(),
                    adapter=nodes.NONE,adapter_strength=1.,video_drop=.7,adapter_on_guide=True)
        with patch.object(nodes,"patch_model",return_value="patched"), patch(
                "codecopsd_test_package.vendor.codec_gazer.gaze",fake_gaze(calls)):
            model, cond = nodes.CodecOPSDAddGuide.execute(enabled=True,image=torch.rand(8,64,64,3),**args).result
            self.assertEqual(model,"patched")
            guide = cond[0][1]["minimax_keyframes"][-1]
            self.assertEqual(tuple(guide[packing.MASK].shape),(2,2,2))
            self.assertTrue(guide[packing.GUIDE_ADAPTER])
            self.assertEqual(calls,[(torch.uint8,(5,3,64,64))])
            # A second guide chains after the first and keeps the first one's mask.
            _, chained = nodes.CodecOPSDAddGuide.execute(enabled=True,image=torch.rand(5,64,64,3),
                                                         **dict(args,positive=cond,frame_idx=17)).result
            self.assertEqual([packing.MASK in k for k in chained[0][1]["minimax_keyframes"]],[True,True])
            for image, enabled in ((torch.rand(1,64,64,3),True),(torch.rand(8,64,64,3),False)):
                model, dense = nodes.CodecOPSDAddGuide.execute(enabled=enabled,image=image,**args).result
                self.assertIs(model,args["model"])
                self.assertNotIn(packing.MASK,dense[0][1]["minimax_keyframes"][-1])
            self.assertEqual(len(calls),2)

    def test_guide_layout(self):
        kf = {"resolved_frame_index":0,"latent":torch.zeros(1,24,2,4,4)}
        r = {"kind":"image","latent_h":4,"latent_w":4}
        full = PackedLayout(3,2,4,4,2,keyframes=[kf],refs=[r])
        guide = torch.tensor([1,0,0,1,0,1,1,0],dtype=torch.bool)
        ref = torch.tensor([0,1,1,1],dtype=torch.bool)
        cond = next(s for s in full.segments if s[2]=="cond")
        self.assertEqual(cond[:2],(3,11))
        dense_ref = torch.ones(4,dtype=torch.bool)
        for refs, guides, kept_ref, spans in [((),((guide,True),),dense_ref,((3,7),)),
                                              ((),((guide,False),),dense_ref,()),
                                              ((ref,),((guide,False),),ref,((7,10),)),
                                              ((ref,),(None,),ref,((11,14),))]:
            kept_guide = guide if guides[0] else torch.ones(8,dtype=torch.bool)
            short, indices, got = packing.compact_layout(full,refs,None,guides)
            chosen = torch.cat([torch.ones(3,dtype=torch.bool),kept_guide,kept_ref,
                                torch.ones(full.seq_len-15,dtype=torch.bool)])
            torch.testing.assert_close(short.position_ids,full.position_ids[chosen])
            self.assertEqual(indices.tolist(),torch.cat([kept_guide,kept_ref]).nonzero().flatten().tolist())
            self.assertEqual(got,spans)
            self.assertEqual(short.seq_len,int(chosen.sum()))
        with self.assertRaisesRegex(ValueError,"guide masks"):
            packing.compact_layout(full,(),None,())

    def test_native_forward_guide(self):
        dit, patcher = tiny_h3()
        fork = nodes.patch_model(patcher, nodes.NONE, 1.)
        self.assertIs(nodes.patch_model(fork, nodes.NONE, 1.), fork)
        with self.assertRaisesRegex(ValueError,"already patched"):
            nodes.patch_model(fork, "other.safetensors", 1.)
        fork.patch_model(load_weights=False)
        ctx, t = torch.randn(1,4,16), torch.tensor([450.])
        kf = {"resolved_frame_index":5,"latent":torch.randn(1,24,2,4,4)}
        mask = torch.tensor([1,0,0,1,0,1,1,0],dtype=torch.bool).reshape(2,2,2)
        payload = dict(keyframes=[kf],cond_video_latents=[kf["latent"]],cond_audio_latents=[],seed=3)
        x = [torch.randn(1,24,7,4,4), torch.randn(1,32,2,37)]
        try:
            with torch.inference_mode():
                dense = dit(x,t,ctx,{},minimax_payload=payload)
                def run(keep, adapt=False):
                    options = {"wrappers":fork.wrappers}
                    g = dict(kf, **{packing.MASK:keep, packing.GUIDE_ADAPTER:adapt})
                    outputs = dit(x,t,ctx,options,minimax_payload=dict(payload,keyframes=[g]))
                    return outputs, options["minimax_h3_layout"]
                identical, full = run(torch.ones_like(mask))
                for a,b in zip(dense,identical):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)
                sparse, compact = run(mask, adapt=True)
                self.assertEqual(full.seq_len - compact.seq_len, 4)
                self.assertEqual([v.shape for v in sparse],[v.shape for v in dense])
                self.assertTrue(all(v.isfinite().all() for v in sparse))
                self.assertFalse(torch.equal(sparse[0],dense[0]))
                self.assertEqual(packing.ACTIVE_REFS.get(), ())
        finally:
            fork.unpatch_model(unpatch_weights=False)

    def test_native_forward_both_stages(self):
        dit, patcher = tiny_h3()
        fork = nodes.patch_model(patcher, nodes.NONE, 1.)
        fork.patch_model(load_weights=False)
        ctx, t = torch.randn(1,4,16), torch.tensor([450.])
        ref = dict(kind="video_audio", latent_t=2, latent_h=4, latent_w=4, ref_audio_t=1)
        mask = torch.tensor([1,0,0,1,0,1,1,0],dtype=torch.bool).reshape(2,2,2)
        payload = dict(cond_video_latents=[torch.randn(1,24,2,4,4)],
                       cond_audio_latents=[torch.randn(1,32,2,1)],refs=[ref], seed=47)
        try:
            with torch.inference_mode():
                for size in [4,8]:
                    x = [torch.randn(1,24,2,size,size), torch.randn(1,32,2,4)]
                    dense = dit(x,t,ctx,{},minimax_payload=payload)
                    def run(keep):
                        options = {"wrappers":fork.wrappers}
                        r = dict(ref, **{packing.MASK:keep})
                        outputs = dit(x,t,ctx,options,minimax_payload=dict(payload,refs=[r]))
                        return outputs, options["minimax_h3_layout"]
                    identical, full = run(torch.ones_like(mask))
                    for a,b in zip(dense,identical):
                        torch.testing.assert_close(a,b,rtol=0,atol=0)
                    sparse, compact = run(mask)
                    self.assertEqual(full.seq_len - compact.seq_len, 4)
                    self.assertEqual([v.shape for v in sparse],[v.shape for v in dense])
                    self.assertTrue(all(v.isfinite().all() for v in sparse))
                    start,stop,_ = next(s for s in full.segments if s[2]=="ref_img")
                    selection = torch.ones(full.seq_len,dtype=torch.bool)
                    selection[start:stop] = mask.flatten()
                    torch.testing.assert_close(compact.position_ids,full.position_ids[selection])
                    self.assertEqual(packing.ACTIVE_REFS.get(), ())
        finally:
            fork.unpatch_model(unpatch_weights=False)

    def test_restored_text_clock(self):
        r = {"kind":"image","latent_h":4,"latent_w":4}
        mask = torch.tensor([1,0,1,0],dtype=torch.bool)
        text = torch.tensor([1,0,1,1,0,1],dtype=torch.bool)
        layout = PackedLayout(4,1,4,4,2,refs=[r])
        short,indices,spans = packing.compact_layout(layout,(mask,),text)
        full = PackedLayout(6,1,4,4,2,refs=[r])
        chosen = torch.cat([text,mask,torch.ones(full.seq_len-10,dtype=torch.bool)])
        torch.testing.assert_close(short.position_ids,full.position_ids[chosen])
        self.assertEqual(indices.tolist(),[0,2])
        self.assertEqual(spans,((4,6),))

    def test_published_adapter_format_and_routing(self):
        # A 50-block miniature exercises the published key layout, fused QKV thirds,
        # final block K/V only, and the opposite SwiGLU half order.
        def block():
            b = torch.nn.Module()
            b.attn = torch.nn.Module()
            b.attn.qkv_proj = torch.nn.Linear(2,6,bias=False)
            b.attn.out_proj = torch.nn.Linear(2,2,bias=False)
            b.mlp = MLP(2,2,operations=torch.nn)
            return b
        holder = torch.nn.Module()
        holder.diffusion_model = torch.nn.Module()
        blocks = holder.diffusion_model.blocks = torch.nn.ModuleList(block() for _ in range(50))
        patcher = ModelPatcher(holder,torch.device("cpu"),torch.device("cpu"))
        state = {}
        for i in range(50):
            for j,target in enumerate(adapter.TARGETS):
                if i==49 and target not in ("attn.to_k","attn.to_v"):
                    continue
                k = f"transformer_blocks.{i}.{target}"
                state[k+".lora_A.weight"] = torch.tensor([[1.,0.]])
                n = 4 if target=="ff.net.0.proj" else 2
                state[k+".lora_B.weight"] = torch.arange(n).float()[:,None]+1+j
        with TemporaryDirectory() as folder:
            path = str(Path(folder)/"small.safetensors")
            save_file(state,path,metadata={"lora_alpha":"1","gazer":"codec"})
            adapter.attach_adapter(patcher,path,1.)
        x = torch.tensor([[1.,2.]]*4)
        qkv,fc1 = blocks[0].attn.qkv_proj,blocks[0].mlp.fc1
        mlp = blocks[0].mlp
        last = blocks[-1].attn.qkv_proj
        with torch.inference_mode():
            base = [layer(x) for layer in (qkv,fc1,last)]
            base_mlp = mlp(x)
            patcher.patch_model(load_weights=False)
            torch.testing.assert_close(mlp(x), base_mlp)  # no active references: native path untouched
            token = packing.ACTIVE_REFS.set(((1,3),))
            try:
                for layer,before,expected in zip((qkv,fc1,last),base,
                        ([1,2,2,3,3,4],[7,8,5,6],[0,0,2,3,3,4])):
                    delta = layer(x)-before
                    torch.testing.assert_close(delta[[0,3]],torch.zeros_like(delta[[0,3]]))
                    torch.testing.assert_close(delta[1], torch.tensor(expected,dtype=x.dtype))
                # The fused fc2 runs on every row; its update (B = [6, 7]) lands on the reference rows only.
                gate,value = fc1(x).chunk(2,dim=-1)
                act = torch.nn.functional.silu(gate)*value
                expected = mlp.fc2(act)
                expected[1:3] += act[1:3,:1]*torch.tensor([6.,7.])
                torch.testing.assert_close(mlp(x), expected)
                torch.testing.assert_close(mlp(x)[[0,3]], base_mlp[[0,3]])
            finally:
                packing.ACTIVE_REFS.reset(token)
                patcher.unpatch_model(unpatch_weights=False)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]],verbosity=2)

