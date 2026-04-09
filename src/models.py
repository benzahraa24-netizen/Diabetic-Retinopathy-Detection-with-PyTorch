import timm, torch, torch.nn as nn
from typing import Tuple

def build_model(backbone: str = "efficientnet_b0", num_classes: int = 5, pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    model = timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes, drop_rate=dropout, global_pool="avg")
    return model

class ModelWithTemperature(nn.Module):
    """Wrap a classifier with temperature scaling for calibration."""
    def __init__(self, model: nn.Module, init_temp: float = 1.0):
        super().__init__()
        self.model = model
        self.log_temp = nn.Parameter(torch.log(torch.tensor(init_temp)))

    def forward(self, x):
        logits = self.model(x)
        T = torch.exp(self.log_temp)
        return logits / T

    @torch.no_grad()
    def temperature(self):
        return torch.exp(self.log_temp).item()
