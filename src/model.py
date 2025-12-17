import torch
import torch.nn as nn
from torchvision import models

def build_model(num_classes=4, pretrained=True):
    """
    Builds a ResNet50 model adapted for 4-class classification.
    """
    # Load ResNet50 with ImageNet weights
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)
    
    # Freeze initial layers to preserve low-level features
    for param in model.parameters():
        param.requires_grad = False
        
    # Unfreeze the last two layers (layer4 and fc) for fine-tuning
    for param in model.layer4.parameters():
        param.requires_grad = True
        
    # Replace the Head
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )
    
    return model