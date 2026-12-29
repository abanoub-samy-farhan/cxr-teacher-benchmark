"""Export the cached BioViL-T embeddings (the ones used as the Phase I teacher) for teacher_benchmark.py.

The validation CSV already holds BioViL-T's 128-d image and report embeddings as JSON lists,
so nothing is recomputed: this guarantees the benchmark uses the same teacher as Phase I.

    python exporters/export_biovilt.py --csv official_val_data.csv --out biovilt.npz
"""
import argparse
import json

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True)
    p.add_argument("--out", default="biovilt.npz")
    a = p.parse_args()

    df = pd.read_csv(a.csv)
    img = np.stack(df["image_embedding"].map(json.loads)).astype(np.float32)
    txt = np.stack(df["report_embedding"].map(json.loads)).astype(np.float32)
    np.savez(a.out, img=img, txt=txt, ids=df["image_path"].astype(str).to_numpy(dtype=str))
    print(f"saved {a.out}: images {img.shape}, reports {txt.shape}")


if __name__ == "__main__":
    main()
