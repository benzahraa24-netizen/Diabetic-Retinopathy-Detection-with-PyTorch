"""
Create train/val/test CSVs from a folder of images and a labels CSV like:
image,level
0001.png,0
...
Usage:
    python scripts/build_split_from_folder.py --images /path/to/train_images --labels labels.csv --out_dir data --val_ratio 0.1 --test_ratio 0.1
"""
import os, csv, argparse, pandas as pd, numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

def main(images, labels, out_dir, val_ratio, test_ratio):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(labels)
    # assume column names
    img_col = "image"
    lbl_col = "level" if "level" in df.columns else "label"
    if "label" not in df.columns:
        df = df.rename(columns={lbl_col: "label"})
    paths, labels_arr = [], []
    for _, r in df.iterrows():
        path = os.path.join(images, str(r[img_col]))
        if os.path.exists(path):
            paths.append(path); labels_arr.append(int(r["label"]))

    X = np.array(paths); y = np.array(labels_arr)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=42)
    for trainval_idx, test_idx in sss1.split(X,y):
        X_trv, X_te = X[trainval_idx], X[test_idx]
        y_trv, y_te = y[trainval_idx], y[test_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio/(1-test_ratio), random_state=42)
    for train_idx, val_idx in sss2.split(X_trv,y_trv):
        X_tr, X_va = X_trv[train_idx], X_trv[val_idx]
        y_tr, y_va = y_trv[train_idx], y_trv[val_idx]

    def dump_csv(x, y, path):
        pd.DataFrame({"image_path": x, "label": y}).to_csv(path, index=False)

    dump_csv(X_tr, y_tr, os.path.join(out_dir, "train.csv"))
    dump_csv(X_va, y_va, os.path.join(out_dir, "val.csv"))
    dump_csv(X_te, y_te, os.path.join(out_dir, "test.csv"))
    print("Saved splits to", out_dir)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--test_ratio", type=float, default=0.1)
    args = ap.parse_args()
    main(args.images, args.labels, args.out_dir, args.val_ratio, args.test_ratio)
