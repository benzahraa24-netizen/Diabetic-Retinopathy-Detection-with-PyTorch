from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import io, torch, numpy as np, cv2
from PIL import Image
import yaml, os
from src.models import build_model
from src.utils.imaging import preprocess_image

app = FastAPI(title="DR Screening Demo API")

CONFIG_PATH = os.environ.get("DR_CONFIG", "configs/effb0_512.yaml")
with open(CONFIG_PATH, "r") as f:
    CFG = yaml.safe_load(f)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TASK = CFG["task"]
NUM_CLASSES = 2 if TASK=="binary" else CFG["data"]["num_classes"]

MODEL = build_model(CFG["model"]["backbone"], num_classes=NUM_CLASSES, pretrained=False).to(DEVICE).eval()
CKPT_PATH = os.path.join(CFG["train"]["save_dir"], CFG["train"]["save_name"])
if os.path.exists(CKPT_PATH):
    MODEL.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        content = await file.read()
        img = Image.open(io.BytesIO(content)).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        x = preprocess_image(img_bgr, CFG["data"]["input_size"]).astype(np.float32)
        x = np.transpose(x, (2,0,1))[None, ...]  # NCHW
        xt = torch.from_numpy(x).to(DEVICE)

        with torch.no_grad():
            logits = MODEL(xt)
            if TASK == "multiclass":
                prob = torch.softmax(logits, 1).cpu().numpy()[0].tolist()
                pred = int(np.argmax(prob))
                referable = int(pred >= CFG["binary_positive_min_label"])
                return JSONResponse({"class": pred, "prob": prob, "referable": referable})
            else:
                p1 = torch.sigmoid(logits[:,1] if logits.ndim==2 else logits.squeeze(1)).cpu().numpy()[0].item()
                pred = int(p1 >= 0.5)
                return JSONResponse({"prob_referable": p1, "referable": pred})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
