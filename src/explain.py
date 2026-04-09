import os, yaml, torch, cv2, numpy as np, pandas as pd
from torch.utils.data import DataLoader
from .datasets import DRDataset
from .models import build_model

def load_config(path):
    with open(path, "r") as f: return yaml.safe_load(f)

def find_last_conv_module(model):
    last = None
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            last = m
    return last

def gradcam_on_batch(model, x, target_layer, class_idx=None):
    activations = []
    gradients = []
    def fwd_hook(module, inp, out):
        activations.append(out.detach())
    def bwd_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())
    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    model.zero_grad(set_to_none=True)
    logits = model(x)
    if class_idx is None:
        class_idx = logits.argmax(1)
    one_hot = torch.zeros_like(logits)
    one_hot[torch.arange(x.size(0)), class_idx] = 1.0
    (logits*one_hot).sum().backward()

    A = activations[-1]          # [B, C, H, W]
    dA = gradients[-1]           # [B, C, H, W]
    weights = dA.mean(dim=(2,3), keepdim=True)   # [B, C, 1, 1]
    cam = (weights * A).sum(dim=1)               # [B, H, W]
    cam = torch.relu(cam)
    cam = cam - cam.amin(dim=(1,2), keepdim=True)
    cam = cam / (cam.amax(dim=(1,2), keepdim=True)+1e-6)
    h1.remove(); h2.remove()
    return cam  # [B, H, W] in [0,1]

def overlay_cam_on_image(img_rgb, cam, alpha=0.35):
    heatmap = cv2.applyColorMap((cam*255).astype(np.uint8), cv2.COLORMAP_JET)[:,:,::-1]
    overlay = (alpha*heatmap + (1-alpha)*img_rgb).astype(np.uint8)
    return overlay

def main(config_path, n=16, out_dir="outputs/cam"):
    cfg = load_config(config_path)
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task = cfg["task"]
    num_classes = 2 if task=="binary" else cfg["data"]["num_classes"]

    ds = DRDataset(cfg["data"]["val_csv"], input_size=cfg["data"]["input_size"], aug=False, task=task, binary_pos_min_label=cfg["binary_positive_min_label"])
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=cfg["data"]["num_workers"])

    model = build_model(cfg["model"]["backbone"], num_classes=num_classes, pretrained=False).to(device).eval()
    ckpt_path = os.path.join(cfg["train"]["save_dir"], cfg["train"]["save_name"])
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    target = find_last_conv_module(model)
    if target is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM. Try a CNN backbone (e.g., efficientnet_b0/resnet50).")

    saved = 0
    for x, y in loader:
        x = x.to(device)
        cam = gradcam_on_batch(model, x, target_layer=target)  # [B,H,W]
        for i in range(x.size(0)):
            if saved>=n: return
            # Convert tensor back to RGB uint8
            xi = x[i].detach().cpu().numpy().transpose(1,2,0)
            xi = (xi*255).clip(0,255).astype(np.uint8)
            cmi = (cam[i].detach().cpu().numpy()*255).astype(np.uint8)
            overlay = overlay_cam_on_image(xi, cmi)
            cv2.imwrite(os.path.join(out_dir, f"cam_{saved:03d}.png"), overlay[:,:,::-1])
            saved += 1

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--out_dir", default="outputs/cam")
    args = ap.parse_args()
    main(args.config, args.n, args.out_dir)
