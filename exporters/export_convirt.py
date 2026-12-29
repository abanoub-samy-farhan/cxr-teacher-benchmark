"""Export ConVIRT (BenchX checkpoint) embeddings for teacher_benchmark.py.

Architecture and preprocessing follow https://github.com/yangzhou12/BenchX :
ResNet-50 + biomed RoBERTa, each followed by a projection head into a shared 768-d space.

    python exporters/export_convirt.py --csv official_val_data.csv --image-root /path/to/images \
        --transform crop --out convirt_crop.npz

--transform crop    Resize(256) + CenterCrop(224), closer to the training transform (better on our validation set)
--transform squash  Resize to 224 x 224, the BenchX evaluation transform
"""
import argparse
import pickle
import types
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet50
from transformers import AutoConfig, AutoModel, AutoTokenizer

LM = "allenai/biomed_roberta_base"


# The checkpoint also stores training objects (optimizer, scheduler). This reader accepts tensors
# and replaces everything else with an empty placeholder, so no code stored in the file is run.
class Stub(dict):
    def __init__(self, *a, **k):
        super().__init__()

    def __setstate__(self, state):
        pass

    def __call__(self, *a, **k):
        return Stub()

    def append(self, x):
        pass

    def extend(self, x):
        pass


SAFE = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"),
        ("torch._utils", "_rebuild_parameter"), ("torch", "Size"), ("torch", "device"),
        ("torch.storage", "UntypedStorage")}


class TensorOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in SAFE or (module == "torch" and name.endswith(("Storage", "Tensor"))):
            return super().find_class(module, name)
        return Stub


def load_weights(path):
    reader = types.ModuleType("tensor_only_pickle")
    reader.Unpickler = TensorOnly
    reader.load = lambda f, **k: TensorOnly(f, **k).load()
    sd = torch.load(path, map_location="cpu", weights_only=False, pickle_module=reader)
    for key in ("state_dict", "model"):
        if key in sd:
            sd = sd[key]
            break
    return {k.removeprefix("module."): v for k, v in sd.items() if torch.is_tensor(v)}


class ConVIRT(nn.Module):
    def __init__(self):
        super().__init__()
        net = resnet50(weights=None)
        self.visual = nn.Module()
        self.visual.model = nn.Sequential(OrderedDict((n, c) for n, c in net.named_children() if n != "fc"))
        self.linguistic = nn.Module()
        self.linguistic.encoder = AutoModel.from_config(AutoConfig.from_pretrained(LM))
        self.vis_proj, self.lin_proj = self.head(2048), self.head(768)

    @staticmethod
    def head(dim):
        return nn.Sequential(nn.Linear(dim, 768), nn.ReLU(), nn.Linear(768, 768))

    def image(self, x):
        return F.normalize(self.vis_proj(self.visual.model(x).flatten(1)), dim=1)

    def text(self, tokens):
        return F.normalize(self.lin_proj(self.linguistic.encoder(**tokens).pooler_output), dim=1)


def build_transform(name):
    resize = {"crop": [transforms.Resize(256), transforms.CenterCrop(224)],
              "squash": [transforms.Resize([224, 224])]}[name]
    return transforms.Compose(resize + [transforms.ToTensor(),
                                        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True)
    p.add_argument("--image-root", required=True)
    p.add_argument("--text-column", default="processed_report_text")
    p.add_argument("--transform", choices=["crop", "squash"], default="crop")
    p.add_argument("--checkpoint", help="local ConVIRT.pth; downloaded from Hugging Face if omitted")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out", default="convirt.npz")
    a = p.parse_args()

    df = pd.read_csv(a.csv)
    if df[a.text_column].isna().any():
        raise ValueError("Some reports are empty.")
    ids, texts = df["image_path"].astype(str).tolist(), df[a.text_column].astype(str).tolist()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ConVIRT()
    weights = load_weights(a.checkpoint or hf_hub_download("youngzhou12/ConVIRT", "ConVIRT.pth"))
    missing, _ = model.load_state_dict(weights, strict=False)
    if missing:
        raise RuntimeError(f"{len(missing)} weights were not loaded, for example {missing[:5]}")
    model.eval().to(device)
    tok, tf = AutoTokenizer.from_pretrained(LM), build_transform(a.transform)

    img, txt = [], []
    with torch.no_grad():
        for i in range(0, len(ids), a.batch_size):
            x = torch.stack([tf(Image.open(Path(a.image_root) / q).convert("RGB")) for q in ids[i:i + a.batch_size]])
            t = tok(texts[i:i + a.batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt")
            img.append(model.image(x.to(device)).cpu())
            txt.append(model.text({k: t[k].to(device) for k in ("input_ids", "attention_mask")}).cpu())
    img, txt = torch.cat(img).numpy(), torch.cat(txt).numpy()
    np.savez(a.out, img=img, txt=txt, ids=np.array(ids, dtype=str))
    print(f"saved {a.out}: images {img.shape}, reports {txt.shape}")


if __name__ == "__main__":
    main()
