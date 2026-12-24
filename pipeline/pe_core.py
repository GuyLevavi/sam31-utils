"""
pe_core.py - offline Perception Encoder (PE-Core) loader and embedding helpers.

Uses open_clip's built-in PE-Core config, so only the weights file is needed (no
Hugging Face access). Default weights location: <kit>/weights/PE-Core-L-14-336/
open_clip_model.safetensors, or set PE_CORE_WEIGHTS to that file or its folder.

    from pe_core import load
    pe = load()                                   # cuda + fp16 when available
    v = pe.embed_images([rgb_uint8_frame, ...])   # (N, 1024) float16, L2-normalized
    t = pe.embed_texts(["a person at night", ...])
    sims = v.astype("float32") @ t.T.astype("float32")
"""
import os
from pathlib import Path

import numpy as np

MODEL = "PE-Core-L-14-336"
_KIT = Path(__file__).resolve().parent


def default_weights(model_name=MODEL):
    env = os.environ.get("PE_CORE_WEIGHTS")
    if env:
        p = Path(env)
        if p.is_dir():                     # accept the folder too
            p = p / "open_clip_model.safetensors"
        if not p.exists():
            raise FileNotFoundError(f"PE_CORE_WEIGHTS={env}: {p} not found")
        return str(p)
    for base in (_KIT / "weights", _KIT.parent / "weights"):
        p = base / model_name / "open_clip_model.safetensors"
        if p.exists():
            return str(p)
    raise FileNotFoundError(
        f"PE-Core weights not found. Put open_clip_model.safetensors under weights/{model_name}/ "
        "or set PE_CORE_WEIGHTS")


class PE:
    def __init__(self, model, tokenizer, device, dtype, image_size):
        self.model, self.tokenizer = model, tokenizer
        self.device, self.dtype, self.size = device, dtype, image_size

    def _prep(self, frames):
        """uint8 RGB HxWx3 list -> normalized (N,3,S,S) tensor, squash-resized like PE's
        own preprocessing (bilinear, mean=std=0.5)."""
        import torch
        import torch.nn.functional as F
        out = []
        for f in frames:
            x = torch.from_numpy(np.array(f, copy=True)).to(self.device).permute(2, 0, 1)[None].float()
            if x.shape[-2:] != (self.size, self.size):
                x = F.interpolate(x, size=(self.size, self.size), mode="bilinear",
                                  antialias=True, align_corners=False)
            out.append(x)
        x = torch.cat(out) / 255.0
        return ((x - 0.5) / 0.5).to(self.dtype)

    def embed_images(self, frames, batch=64):
        import torch
        vecs = []
        with torch.inference_mode():
            for i in range(0, len(frames), batch):
                v = self.model.encode_image(self._prep(frames[i:i + batch]))
                vecs.append(torch.nn.functional.normalize(v.float(), dim=-1).half().cpu().numpy())
        return np.concatenate(vecs) if vecs else np.zeros((0, 1024), np.float16)

    def embed_texts(self, texts):
        import torch
        with torch.inference_mode():
            t = self.model.encode_text(self.tokenizer(list(texts)).to(self.device))
            return torch.nn.functional.normalize(t.float(), dim=-1).half().cpu().numpy()


def load(weights=None, model_name=MODEL, device=None, half=True):
    import open_clip
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _, _ = open_clip.create_model_and_transforms(
        model_name, pretrained=None, image_mean=(0.5,) * 3, image_std=(0.5,) * 3,
        image_interpolation="bilinear", image_resize_mode="squash")
    if weights and Path(weights).is_dir():
        weights = str(Path(weights) / "open_clip_model.safetensors")
    open_clip.load_checkpoint(model, weights or default_weights(model_name))
    dtype = torch.float16 if (half and device != "cpu") else torch.float32
    model = model.eval().to(device=device, dtype=dtype)
    size = model.visual.image_size if hasattr(model.visual, "image_size") else 336
    size = size[0] if isinstance(size, (tuple, list)) else int(size)
    return PE(model, open_clip.get_tokenizer(model_name), device, dtype, size)
