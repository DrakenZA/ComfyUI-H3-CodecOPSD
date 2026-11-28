"""Linux CPU smoke test for the pinned encoder, patched decoder and H3 token cadence."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from vendor.codec_gazer import gaze

torch.manual_seed(22)
for frames in (1, 5, 22):
    rgb = torch.randint(0, 256, (frames, 3, 64, 96), dtype=torch.uint8)
    if frames > 1:
        rgb[1:] = rgb[0].clone()
        rgb[2:, :, :32, :32] = 0
    result = gaze(rgb[0] if frames == 1 else rgb, drop=.70, vlm=True)
    expected = {1:1,5:2,22:7}[frames]
    assert result.keep.shape == (expected, 2, 3)
    assert result.keep.any() and torch.all(result.vlm_keep | ~result.keep)
    if frames > 1:
        assert not result.keep.all()
    print(f"{frames} frame(s): {int(result.keep.sum())}/{result.keep.numel()} DiT rows")

