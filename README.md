# H3 CodecOPSD for ComfyUI

Use codec-pruned image and video references with the native MiniMax H3 Ref2VA model and the SelfLift H3 sampler. The reference node computes each codec mask once. Both SelfLift stages use that mask on the reference’s original grid, even when the generation grid changes. Set **enabled** to **off** to run the native conditioning path for comparison.

## Install on Colab

Start with a working native H3 Ref2VA workflow. The integration was tested against [ComfyUI b5a432157](https://github.com/Comfy-Org/ComfyUI/commit/b5a432157de6b8884f81104cd02926adf4d597e4). It uses the H3 `PackedLayout`, `_cond_video_rows` and Qwen3-VL APIs from that revision. Use the Python environment that runs your ComfyUI. Change `comfy` below if your notebook puts ComfyUI elsewhere.

Run this cell before starting ComfyUI, or restart the ComfyUI process afterwards.

```python
from pathlib import Path
import subprocess, sys

comfy = Path("/content/ComfyUI")
assert (comfy / "main.py").is_file(), "Set comfy to your ComfyUI directory"
pkg = comfy / "custom_nodes" / "ComfyUI-H3-CodecOPSD"
if not pkg.exists():
    subprocess.check_call(["git", "clone", "https://github.com/DrakenZA/ComfyUI-H3-CodecOPSD.git", str(pkg)])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(pkg / "requirements.txt")])
subprocess.check_call([sys.executable, str(pkg / "tests" / "codec_smoke.py")])
```

For the trained adapter, download the **Ref2VA** weights into ComfyUI's LoRA directory. The base H3 model and SelfLift come from your existing workflow.

```python
from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id="HikariDawn/CodecOPSD-H3-Ref2VA",
    filename="codecopsd_minimax_h3_ref2va.safetensors",
    revision="0a46b8c7376b51e08e071c253692ab9bea6c8f70",
    local_dir=str(comfy / "models" / "loras"),
)
```

The package uses the authors' pinned x264 encoder and native Linux reader. It uses ComfyUI's existing PyTorch and model loader. Linux x86-64 and aarch64 reader wheels are listed in `requirements.txt`.

## Connect to SelfLift

1. Replace **MiniMax H3 Reference to Video** with **H3 CodecOPSD Reference to Video**. Reconnect the same prompt, native H3 CLIP, video VAE, references, canvas and length. The audio inputs follow the native node's ordering.
2. Feed your Ref2VA **MODEL** into the new node. Select **codecopsd_minimax_h3_ref2va.safetensors** inside this node, using strength **1.0**, **video_drop 0.70** and **prune_qwen on** as the initial settings. Loading this adapter through a standard LoRA loader would also modify generated rows.
3. Wire its **model**, **positive** and **latent** outputs to SelfLift's **model**, **positive** and **latent_image**. Keep your negative conditioning, VAE, standard Euler sampler and sigmas as in your working graph. Leave **model_hires** empty to use the same patched model in both passes.
4. If your workflow uses a separate high-resolution checkpoint, pass that checkpoint through **H3 CodecOPSD Patch Additional Model** with the same adapter settings. Feed its output to **model_hires**. Both stages still share the positive conditioning from step 3.

**(pruning only)** runs the sparse layout without adapter weights. **prune_qwen** also removes selected vision rows before the native Qwen language model, carrying their original rotary positions and DeepStack features. Disable it for a DiT-only comparison. Native Qwen conditioning is required for vision pruning. Pictures use the released image thresholds. **video_drop** sets the requested video fraction subject to the upstream codec selection rules. The console prints retained and total visual DiT rows per reference. Generated audio, reference audio, and generated video rows retain their native lengths.

## Colab validation

Run once with **enabled off**, then with **enabled on**, using a fixed seed, prompt, reference clip and sampler settings. Compare reference fidelity, motion, peak memory and denoising time. Measure conditioning separately if you want to distinguish first-run codec/Qwen cost from sampling time. If testing a separate high-resolution model, bypass its additional patch for the baseline as well.

Local checks used CPU only. The Linux codec smoke test covers a picture and videos of 5 and 22 frames. The integration tests use native H3 code with miniature weights, dense and sparse references, two target sizes, text position checks and a synthetic adapter using the published 50-block key format. Real checkpoint output quality, VRAM use and Colab speed still need a generation run. LoRA factors are stored on the host and cast per active projection, which can affect timing on offloaded models. The supported path is the native Ref2VA reference node. Draken window-generated references, HyperFlow's separate compressed transformer and H3-Image have different integration paths.

To run the native CPU checks after installation:

```python
subprocess.check_call([sys.executable, str(pkg / "tests" / "test_cpu.py")])
```

## Credits and license

CodecOPSD is by Boyang Wang, Kevin Blackburn-Matzen, Oindrila Saha, Matheus Gadelha and Zezhou Cheng. The codec gazer and configuration under `vendor/` are taken from [Kiteretsu77/CodecOPSD at edc112d](https://github.com/Kiteretsu77/CodecOPSD/tree/edc112d1b1979408f2aa436709f39a5eea146053). See the included LICENSE for the upstream research-use terms and separate commercial licensing. Model weights and the codec reader retain their respective licenses. [Ref2VA adapter](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA)

