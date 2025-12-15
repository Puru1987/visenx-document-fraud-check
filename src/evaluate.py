import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from dataset import FraudDetectionDataset, get_transforms
from models import get_model
from torch.utils.data import DataLoader

def evaluate_model(model_path, data_dir):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Dataset
    dataset = FraudDetectionDataset(data_dir, transform=get_transforms(train=False), mode='val')
    if len(dataset) == 0:
        print("Dataset is empty.")
        return

    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    class_names = dataset.classes

    # Load Model
    model = get_model(device, num_classes=len(class_names), pretrained=False)
    if model_path and os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model from {model_path}")
    else:
        print("Model file not found.")
        return

    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Metrics
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

import os
if __name__ == "__main__":
    # Example usage
    data_dir = "data"
    model_path = "fraud_detection_model.pth"
    evaluate_model(model_path, data_dir)
