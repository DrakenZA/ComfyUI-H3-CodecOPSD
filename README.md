# H3 CodecOPSD for ComfyUI

Use codec-pruned image and video references with the native MiniMax H3 Ref2VA model and the SelfLift H3 sampler. The reference node computes each codec mask once. Both SelfLift stages use that mask on the reference’s original grid, even when the generation grid changes. Set **enabled** to **off** to run the native conditioning path for comparison.

## Installation

Start with a working native H3 Ref2VA workflow. The integration was tested against [ComfyUI b5a432157](https://github.com/Comfy-Org/ComfyUI/commit/b5a432157de6b8884f81104cd02926adf4d597e4). It uses the H3 `PackedLayout`, `_cond_video_rows` and Qwen3-VL APIs from that revision.

From your ComfyUI directory on Linux, run these commands with the Python environment that runs ComfyUI.

```sh
git clone https://github.com/DrakenZA/ComfyUI-H3-CodecOPSD.git custom_nodes/ComfyUI-H3-CodecOPSD
python -m pip install -r custom_nodes/ComfyUI-H3-CodecOPSD/requirements.txt
python custom_nodes/ComfyUI-H3-CodecOPSD/tests/codec_smoke.py
```

For the trained adapter, save the weights in `models/loras/`, then restart ComfyUI. The base H3 model and SelfLift come from your existing workflow. [Download the Ref2VA adapter](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/0a46b8c7376b51e08e071c253692ab9bea6c8f70/codecopsd_minimax_h3_ref2va.safetensors)

The package uses the authors' pinned x264 encoder and native Linux reader. It uses ComfyUI's existing PyTorch and model loader. Linux x86-64 and aarch64 reader wheels are listed in `requirements.txt`.

## Connect to SelfLift

1. Replace **MiniMax H3 Reference to Video** with **H3 CodecOPSD Reference to Video**. Reconnect the same prompt, native H3 CLIP, video VAE, references, canvas and length. The audio inputs follow the native node's ordering.
2. Feed your Ref2VA **MODEL** into the new node. Select **codecopsd_minimax_h3_ref2va.safetensors** inside this node, using strength **1.0**, **video_drop 0.70** and **prune_qwen on** as the initial settings. Loading this adapter through a standard LoRA loader would also modify generated rows.
3. Wire its **model**, **positive** and **latent** outputs to SelfLift's **model**, **positive** and **latent_image**. Keep your negative conditioning, VAE, standard Euler sampler and sigmas as in your working graph. Leave **model_hires** empty to use the same patched model in both passes.
4. If your workflow uses a separate high-resolution checkpoint, pass that checkpoint through **H3 CodecOPSD Patch Additional Model** with the same adapter settings. Feed its output to **model_hires**. Both stages still share the positive conditioning from step 3.

**(pruning only)** runs the sparse layout without adapter weights. **prune_qwen** also removes selected vision rows before the native Qwen language model, carrying their original rotary positions and DeepStack features. Disable it for a DiT-only comparison. Native Qwen conditioning is required for vision pruning. Pictures use the released image thresholds. Turn **prune_images** off to keep every token of picture references, for both the DiT and Qwen. Video references are still pruned, and the adapter still runs on the pictures' tokens. **video_drop** sets the requested video fraction subject to the upstream codec selection rules. Generated audio, reference audio, and generated video rows retain their native lengths.

The console reports what was culled, with lines starting `CodecOPSD`: the DiT tokens kept per reference or guide, the Qwen vision tokens kept and the text encoder's input length, the sampled sequence length before and after pruning with the reference and guide token counts (once per layout, so once per SelfLift stage), and the loaded adapter.

## Video guides (experimental)

**H3 CodecOPSD Add Guide (experimental)** replaces **Add Guide for MiniMax H3** and prunes the tokens of a guide clip (5 or more frames). Its inputs match the native node, plus **model**, the adapter settings, **video_drop**, **adapter_on_guide** and **enabled**. Wire its **model** and **positive** outputs onward. Several guide nodes can be chained.

- A guide clip adds as many tokens as the frames it covers at the output resolution, so pruning long guides shortens the sequence the most.
- The published adapter was trained on Ref2VA references, not on guides. **adapter_on_guide** off (the default) prunes the guide without changing how it is processed. On also runs the adapter on the guide's kept tokens. Compare both against **enabled off**.
- Single-image and audio guides stay dense. With context windows, the cropped guides of each window also stay dense.
- The guide node and the reference node can patch the same MODEL. When both are used, give them the same adapter and strength.
- Not supported with SelfLift: its high-resolution stage needs separate guide handling.

## Validation

Run once with **enabled off**, then with **enabled on**, using a fixed seed, prompt, reference clip and sampler settings. Compare reference fidelity, motion, peak memory and denoising time. Measure conditioning separately if you want to distinguish first-run codec/Qwen cost from sampling time. If testing a separate high-resolution model, bypass its additional patch for the baseline as well.

Local checks used CPU only. The Linux codec smoke test covers a picture and videos of 5 and 22 frames. The integration tests use native H3 code with miniature weights, dense and sparse references, two target sizes, text position checks and a synthetic adapter using the published 50-block key format. Output quality, VRAM use and denoising speed still need to be measured with a full checkpoint. LoRA factors are stored on the host and cast per active projection, which can affect timing on offloaded models. The supported path is the native Ref2VA reference node. The guide node is covered by the same miniature tests but has no trained adapter. Draken window-generated references, HyperFlow's separate compressed transformer and H3-Image have different integration paths.

Run the native CPU checks from the ComfyUI directory.

```sh
python custom_nodes/ComfyUI-H3-CodecOPSD/tests/test_cpu.py
```

## Credits and license

CodecOPSD is by Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha and Zezhou Cheng. The codec gazer and configuration under `vendor/` are taken from [Kiteretsu77/CodecOPSD at edc112d](https://github.com/Kiteretsu77/CodecOPSD/tree/edc112d1b1979408f2aa436709f39a5eea146053). See the included LICENSE for the upstream research-use terms and separate commercial licensing. Model weights and the codec reader retain their respective licenses. [Ref2VA adapter](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA)

