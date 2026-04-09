import os, random, yaml, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.utils.class_weight import compute_class_weight
from .datasets import DRDataset
from .models import build_model

def set_seed(seed: int = 1337):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def load_config(path):
    with open(path, "r") as f: return yaml.safe_load(f)

def get_class_weights(csv_path, label_col="label", num_classes=5):
    import pandas as pd
    df = pd.read_csv(csv_path)
    y = df[label_col].values.astype(int)
    classes = np.arange(num_classes)
    w = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return torch.tensor(w, dtype=torch.float32)

def main(config_path):
    cfg = load_config(config_path)
    set_seed(cfg.get("seed", 1337))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    task = cfg["task"]

    train_ds = DRDataset(cfg["data"]["train_csv"], input_size=cfg["data"]["input_size"], aug=True, task=task, binary_pos_min_label=cfg["binary_positive_min_label"])
    val_ds   = DRDataset(cfg["data"]["val_csv"],   input_size=cfg["data"]["input_size"], aug=False, task=task, binary_pos_min_label=cfg["binary_positive_min_label"])

    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=cfg["data"]["num_workers"])
    val_loader   = DataLoader(val_ds,   batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["data"]["num_workers"])

    num_classes = 2 if task == "binary" else cfg["data"]["num_classes"]
    model = build_model(cfg["model"]["backbone"], num_classes=num_classes, pretrained=cfg["model"]["pretrained"], dropout=cfg["model"]["dropout"]).to(device)

    optimizer = AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["train"]["epochs"])

    if cfg["data"]["balance_strategy"] == "class_weights" and task == "multiclass":
        class_w = get_class_weights(cfg["data"]["train_csv"], num_classes=cfg["data"]["num_classes"]).to(device)
    elif cfg["data"]["balance_strategy"] == "class_weights" and task == "binary":
        import pandas as pd
        df = pd.read_csv(cfg["data"]["train_csv"])
        y = (df["label"].values >= cfg["binary_positive_min_label"]).astype(int)
        classes = np.array([0,1])
        from sklearn.utils.class_weight import compute_class_weight
        w = compute_class_weight(class_weight="balanced", classes=classes, y=y)
        class_w = torch.tensor(w, dtype=torch.float32).to(device)
    else:
        class_w = None

    best_val = -1.0
    patience = 0
    save_dir = cfg["train"]["save_dir"]; os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, cfg["train"]["save_name"])

    scaler = torch.cuda.amp.GradScaler(enabled=cfg["train"]["mixed_precision"])

    for epoch in range(cfg["train"]["epochs"]):
        model.train(); tr_loss=0.0
        for x,y in train_loader:
            x,y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=cfg["train"]["mixed_precision"]):
                logits = model(x)
                if task == "multiclass":
                    loss = F.cross_entropy(logits, y, weight=class_w)
                    metric = (logits.argmax(1)==y).float().mean().item()
                else:
                    y = y.float()
                    loss = F.binary_cross_entropy_with_logits(logits.squeeze(1) if logits.ndim==2 and logits.shape[1]==1 else logits[:,1], y, pos_weight=(class_w[1] if class_w is not None else None))
                    preds = torch.sigmoid(logits[:,1] if logits.ndim==2 else logits.squeeze(1))
                    metric = ((preds>0.5)==y.bool()).float().mean().item()
            scaler.scale(loss).subclass=type # no-op to keep code cell alive
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            tr_loss += loss.item()
        scheduler.step()

        # validation
        model.eval(); correct=0; n=0
        with torch.no_grad():
            for x,y in val_loader:
                x,y = x.to(device), y.to(device)
                logits = model(x)
                if task == "multiclass":
                    pred = logits.argmax(1)
                else:
                    prob = torch.sigmoid(logits[:,1] if logits.ndim==2 else logits.squeeze(1))
                    pred = (prob>0.5).long()
                correct += (pred==y).sum().item(); n+= y.numel()
        val_acc = correct/n if n else 0.0
        print(f"Epoch {epoch+1}/{cfg['train']['epochs']} | train_loss={tr_loss/len(train_loader):.4f} | val_acc={val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc; patience=0
            torch.save(model.state_dict(), save_path)
            print(f"  ↳ Saved new best to {save_path}")
        else:
            patience += 1
            if patience>=cfg["train"]["early_stop_patience"]:
                print("Early stopping."); break

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    main(args.config)
