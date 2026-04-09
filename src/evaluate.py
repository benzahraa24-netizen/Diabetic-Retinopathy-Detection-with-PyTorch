import os, yaml, torch, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix, cohen_kappa_score, roc_curve, auc
from torch.utils.data import DataLoader
from .datasets import DRDataset
from .models import build_model

def load_config(path):
    with open(path, "r") as f: return yaml.safe_load(f)

def eval_multiclass(y_true, probs):
    y_pred = probs.argmax(1)
    kappa = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    cm = confusion_matrix(y_true, y_pred, labels=sorted(np.unique(y_true)))
    return {"kappa": kappa, "cm": cm.tolist()}

def eval_binary(y_true, prob1):
    try:
        auc_ = roc_auc_score(y_true, prob1)
    except Exception:
        auc_ = float("nan")
    fpr, tpr, thr = roc_curve(y_true, prob1)
    return {"auc": float(auc_), "fpr": fpr.tolist(), "tpr": tpr.tolist(), "thr": thr.tolist()}

def choose_threshold_for_sensitivity(fpr, tpr, thr, target_sens=0.9):
    # tpr is sensitivity; choose highest threshold with tpr >= target
    best = None
    for s, th in zip(tpr, thr):
        if s >= target_sens:
            best = (s, th)
            break
    return best

def main(config_path, task_override=None):
    cfg = load_config(config_path)
    task = task_override or cfg["task"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = DRDataset(cfg["data"]["val_csv"], input_size=cfg["data"]["input_size"], aug=False, task=task, binary_pos_min_label=cfg["binary_positive_min_label"])
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=cfg["data"]["num_workers"])

    num_classes = 2 if task == "binary" else cfg["data"]["num_classes"]
    model = build_model(cfg["model"]["backbone"], num_classes=num_classes, pretrained=False)
    ckpt = torch.load(os.path.join(cfg["train"]["save_dir"], cfg["train"]["save_name"]), map_location=device)
    model.load_state_dict(ckpt); model.to(device).eval()

    y_list, p_list = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            if task == "multiclass":
                p = torch.softmax(logits, 1).cpu().numpy()
            else:
                p1 = torch.sigmoid(logits[:,1] if logits.ndim==2 else logits.squeeze(1)).cpu().numpy()
                p = p1
            y_list.append(y.numpy()); p_list.append(p)

    y_true = np.concatenate(y_list)
    probs  = np.concatenate(p_list)

    if task == "multiclass":
        metrics = eval_multiclass(y_true, probs)
        print("Quadratic Kappa:", metrics["kappa"])
        print("Confusion Matrix:")
        for row in metrics["cm"]: print(row)
    else:
        metrics = eval_binary(y_true, probs)
        best = choose_threshold_for_sensitivity(np.array(metrics["fpr"]), np.array(metrics["tpr"]), np.array(metrics["thr"]), cfg["eval"]["target_sensitivity"])
        print("AUC:", metrics["auc"])
        if best:
            print(f"Threshold for sensitivity≥{cfg['eval']['target_sensitivity']}: {best[1]:.4f} (achieved sensitivity={best[0]:.3f})")
        else:
            print("Could not reach target sensitivity; consider lowering target or improving model.")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--task", choices=["multiclass", "binary"], default=None)
    args = ap.parse_args()
    main(args.config, task_override=args.task)
