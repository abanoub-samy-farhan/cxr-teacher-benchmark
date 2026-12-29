"""Export EmbeddingGemma for Biomedicine embeddings for teacher_benchmark.py.

Model: google/embeddinggemma-biomed (768-d, Health AI Developer Foundations terms).
Images get no prefix. Reports can use either of the model card's two formats:
    query     "task: search result | query: ..."   mean recall 40.3% on our validation set (default)
    document  "title: none | text: ..."            mean recall 36.6%

    pip install -U "sentence-transformers[image]>=6.1.0" transformers
    python exporters/export_embeddinggemma.py --model /path/to/model --csv official_val_data.csv \
        --image-root /path/to/images --out embeddinggemma.npz

A CPU needs about 13 seconds per image, so the work can be split over several machines:
    ... --shard 0/4 --out part0.npz      (and 1/4, 2/4, 3/4)
    python exporters/export_embeddinggemma.py --merge part0.npz part1.npz part2.npz part3.npz --out embeddinggemma.npz
"""
import argparse
import time
from pathlib import Path

import numpy as np

PREFIX = {"query": "task: search result | query: ", "document": "title: none | text: "}


def merge(paths, out):
    """Join the shards back into the original study order."""
    parts = [np.load(p, allow_pickle=False) for p in paths]
    rows = np.concatenate([q["rows"] for q in parts])
    if not np.array_equal(np.sort(rows), np.arange(len(rows))):
        raise ValueError("shards are missing or repeated")
    order = np.argsort(rows)
    data = {k: np.concatenate([q[k] for q in parts])[order] for k in ("img", "txt", "ids")}
    np.savez(out, **data)
    print(f"saved {out}: images {data['img'].shape}, reports {data['txt'].shape}")


def export(a):
    import pandas as pd
    import torch
    from sentence_transformers import SentenceTransformer

    df = pd.read_csv(a.csv)
    if df[a.text_column].isna().any():
        raise ValueError("Some reports are empty.")
    part, parts = map(int, a.shard.split("/"))
    rows = np.arange(len(df))[part::parts]
    df = df.iloc[rows]
    ids, reports = df["image_path"].astype(str).tolist(), df[a.text_column].astype(str).tolist()

    gpu = torch.cuda.is_available()
    dtype = torch.bfloat16 if gpu and torch.cuda.is_bf16_supported() else torch.float32   # never float16
    model = SentenceTransformer(a.model, device="cuda" if gpu else "cpu", model_kwargs={"dtype": dtype},
                                config_kwargs={"audio_config": None})
    encode = lambda x, **k: model.encode(x, batch_size=a.batch_size, normalize_embeddings=True, **k)

    txt = encode([PREFIX[a.report_format] + r for r in reports])
    img, start = [], time.time()
    for i in range(0, len(ids), 40):
        img.append(encode([{"image": str(Path(a.image_root) / q)} for q in ids[i:i + 40]]))
        print(f"{min(i + 40, len(ids))}/{len(ids)} images, {time.time() - start:.0f} s", flush=True)
    img = np.concatenate(img)
    np.savez(a.out, img=img, txt=txt, ids=np.array(ids, dtype=str), rows=rows)
    print(f"saved {a.out}: images {img.shape}, reports {txt.shape}, finite {bool(np.isfinite(img).all())}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--merge", nargs="+", help="join finished shards instead of running the model")
    p.add_argument("--model", default="google/embeddinggemma-biomed")
    p.add_argument("--csv")
    p.add_argument("--image-root")
    p.add_argument("--text-column", default="processed_report_text")
    p.add_argument("--report-format", choices=list(PREFIX), default="query")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--out", default="embeddinggemma.npz")
    a = p.parse_args()
    if a.merge:
        merge(a.merge, a.out)
    elif a.csv and a.image_root:
        export(a)
    else:
        p.error("give --csv and --image-root, or --merge")


if __name__ == "__main__":
    main()
