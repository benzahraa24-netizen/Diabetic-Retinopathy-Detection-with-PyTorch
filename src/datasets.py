import os, cv2, numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
from albumentations import Compose, Normalize, HorizontalFlip, ShiftScaleRotate, RandomBrightnessContrast, CLAHE
from albumentations.pytorch import ToTensorV2
from .utils.imaging import preprocess_image

class DRDataset(Dataset):
    def __init__(self, csv_path, img_col="image_path", label_col="label", input_size=512, aug=True, task="multiclass", binary_pos_min_label=2):
        self.df = pd.read_csv(csv_path)
        self.img_col = img_col
        self.label_col = label_col
        self.size = input_size
        self.aug = aug
        self.task = task
        self.binary_pos_min_label = binary_pos_min_label
        self.transform = self._build_transform()

    def _build_transform(self):
        if self.aug:
            tr = Compose([
                CLAHE(clip_limit=2.0, tile_grid_size=(8,8), p=0.5),
                ShiftScaleRotate(shift_limit=0.02, scale_limit=0.1, rotate_limit=15, p=0.5),
                HorizontalFlip(p=0.5),
                RandomBrightnessContrast(0.1, 0.1, p=0.5),
                Normalize(),
                ToTensorV2()
            ])
        else:
            tr = Compose([
                CLAHE(clip_limit=2.0, tile_grid_size=(8,8), p=1.0),
                Normalize(),
                ToTensorV2()
            ])
        return tr

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = row[self.img_col]
        label = int(row[self.label_col])
        if self.task == "binary":
            label = 1 if label >= self.binary_pos_min_label else 0
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            raise FileNotFoundError(f"Image not found: {path}")
        img = preprocess_image(img_bgr, self.size)
        out = self.transform(image=img)
        x = out["image"]
        y = torch.tensor(label, dtype=torch.long)
        return x, y
