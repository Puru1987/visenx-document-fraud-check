import torch
import torch.nn as nn
from torchvision import models

class FraudDetectionModel(nn.Module):
    def __init__(self, num_classes: int = 4, pretrained: bool = True):
        """
        Args:
            num_classes: Number of output classes (Real, Screen, Photocopy, Edited).
            pretrained: Whether to use ImageNet pretrained weights.
        """
        super(FraudDetectionModel, self).__init__()
        
        # Use MobileNetV3 Small for efficiency
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = models.mobilenet_v3_small(weights=weights)
        
        # Replace the classifier head
        # MobileNetV3 classifier structure: Sequential(Linear, Hardswish, Dropout, Linear)
        in_features = self.backbone.classifier[0].in_features
        
        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.Hardswish(),
            nn.Dropout(p=0.2),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

def get_model(device: torch.device, num_classes: int = 4, pretrained: bool = True):
    model = FraudDetectionModel(num_classes=num_classes, pretrained=pretrained)
    model = model.to(device)
    return model
