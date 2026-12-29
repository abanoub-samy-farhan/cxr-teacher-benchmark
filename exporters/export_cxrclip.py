"""Export CXR-CLIP embeddings for teacher_benchmark.py.

Fixes the earlier near-random CXR-CLIP result. The model's encode_image() and
encode_text() return features BEFORE the projection layers that map images and
reports into the shared space. Those layers have to be applied separately, as the
official evaluator does (cxrclip/evaluator.py).

    git clone https://github.com/Soombit-ai/cxr-clip.git
    pip install omegaconf
    python exporters/export_cxrclip.py --repo cxr-clip --ckpt swint_m.tar \
        --csv official_val_data.csv --image-root /path/to/mimic_cxr_jpg_dataset \
        --out cxrclip.npz
"""
import argparse
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


# transformers 5 renamed the Swin layers; the checkpoint uses the old names.
SWIN_RENAMES = [
    ("attention.self.relative_position_bias_table", "attention.relative_position_bias.relative_position_bias_table"),
    ("attention.self.query", "attention.q_proj"), ("attention.self.key", "attention.k_proj"),
    ("attention.self.value", "attention.v_proj"), ("attention.output.dense", "attention.o_proj"),
    ("intermediate.dense", "mlp.fc1"), ("output.dense", "mlp.fc2")]


def rename_swin(key):
    if key.startswith("image_encoder."):
        for old, new in SWIN_RENAMES:
            if old in key:
                return key.replace(old, new)
    return key


def load_model(repo, ckpt_path, device):
    from transformers import AutoTokenizer
    # Load only cxrclip.model. The package's __init__ pulls in training-only dependencies.
    pkg = types.ModuleType("cxrclip")
    pkg.__path__ = [str(Path(repo).resolve() / "cxrclip")]
    sys.modules["cxrclip"] = pkg
    from cxrclip.model import build_model

    # weights_only=False runs code stored in the file: use only the official checkpoint.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"]["pretrained_model_name_or_path"])
    model = build_model(cfg["model"], cfg["loss"], tokenizer)
    weights = ckpt["model"]
    if any("attention.q_proj" in k for k in model.image_encoder.state_dict()):
        weights = {rename_swin(k): v for k, v in weights.items()}
    missing, unexpected = model.load_state_dict(weights, strict=False)
    unexpected = [k for k in unexpected if not k.endswith(("relative_position_index", "position_ids"))]
    print(f"missing keys: {list(missing)}\nunexpected keys: {list(unexpected)}")
    if missing:
        raise RuntimeError("Some weights were not loaded, so the embeddings would be wrong.")
    if not model.projection:
        raise RuntimeError("This checkpoint has no projection head. Expected an official CXR-CLIP checkpoint.")
    return model.to(device).eval(), tokenizer, cfg


def image_transform(cfg):
    size = cfg["base"]["image_size"]
    # Official evaluation: Swin uses mean/std 0.5, ResNet uses ImageNet values.
    resnet = cfg["model"]["image_encoder"]["name"] == "resnet"
    mean, std = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) if resnet else ([0.5] * 3, [0.5] * 3)
    return transforms.Compose([transforms.Resize(size), transforms.CenterCrop(size),
                               transforms.ToTensor(), transforms.Normalize(mean, std)])


@torch.no_grad()
def embed_images(model, x):
    return F.normalize(model.image_projection(model.encode_image(x)), dim=1)


@torch.no_grad()
def embed_texts(model, tokens):
    return F.normalize(model.text_projection(model.encode_text(tokens)), dim=1)


def recall(img, txt):
    s = img @ txt.T
    d = np.diag(s)
    for name, r in (("image to text", (s > d[:, None]).sum(1)), ("text to image", (s > d[None]).sum(0))):
        print(name, " ".join(f"R@{k} {100 * np.mean(r < k):.2f}%" for k in (1, 5, 10)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--image-root", required=True)
    p.add_argument("--out", default="cxrclip.npz")
    p.add_argument("--text-column", default="processed_report_text")
    p.add_argument("--batch-size", type=int, default=32)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, cfg = load_model(a.repo, a.ckpt, device)
    tf = image_transform(cfg)
    df = pd.read_csv(a.csv)
    if df[a.text_column].isna().any():
        raise ValueError("Some reports are empty.")
    ids, texts = df["image_path"].astype(str).tolist(), df[a.text_column].astype(str).tolist()

    img, txt = [], []
    for i in range(0, len(df), a.batch_size):
        # An unreadable image stops the run. A blank image would quietly lower the score.
        x = torch.stack([tf(Image.open(Path(a.image_root) / q).convert("RGB")) for q in ids[i:i + a.batch_size]])
        t = tokenizer(texts[i:i + a.batch_size], padding="longest", truncation=True,
                      max_length=cfg["base"]["text_max_length"], return_tensors="pt")
        img.append(embed_images(model, x.to(device)).cpu())
        txt.append(embed_texts(model, t.to(device)).cpu())
    img, txt = torch.cat(img).numpy(), torch.cat(txt).numpy()
    np.savez(a.out, img=img, txt=txt, ids=np.array(ids, dtype=str))
    print(f"saved {a.out}: images {img.shape}, reports {txt.shape}")
    recall(img, txt)


if __name__ == "__main__":
    main()
