import torch
import cv2
import numpy as np
from PIL import Image
from models import get_model
from preprocessing import compute_fft_magnitude, detect_moire_peaks, compute_lbp_texture, error_level_analysis, check_blurriness
from torchvision import transforms

from config import FraudConfig

class FraudDetector:
    def __init__(self, model_path: str = None, device: str = 'cpu'):
        self.device = torch.device(device)
        self.classes = FraudConfig.get_enabled_classes()
        self.model = get_model(self.device, num_classes=len(self.classes), pretrained=False)
        
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Loaded model from {model_path}")
        else:
            print("Warning: No model path provided or file not found. Using random weights.")
            
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, image_path: str):
        """
        Runs the full fraud detection pipeline.
        Returns a dictionary with scores and verdict.
        """
        results = {
            "is_fraud": False,
            "reasons": [],
            "scores": {}
        }
        
        # 1. Classical CV Checks
        # Moiré Detection (Screen)
        if FraudConfig.ENABLE_MOIRE_CHECK:
            magnitude = compute_fft_magnitude(image_path)
            peaks, has_moire = detect_moire_peaks(magnitude)
            results["scores"]["moire_peaks"] = int(peaks)
            if has_moire:
                results["reasons"].append("Detected Moiré patterns (Screen Recapture)")
            
        # Blur Detection
        if FraudConfig.ENABLE_BLUR_CHECK:
            variance, is_blurry = check_blurriness(image_path, threshold=FraudConfig.BLUR_VARIANCE_THRESHOLD)
            results["scores"]["blur_variance"] = float(variance)
            if is_blurry:
                results["reasons"].append("Image is too blurry")

        # ELA (Manipulation)
        if FraudConfig.ENABLE_ELA_CHECK:
            _, ela_score = error_level_analysis(image_path)
            results["scores"]["ela_score"] = float(ela_score)
            if ela_score > FraudConfig.ELA_SCORE_THRESHOLD:
                results["reasons"].append("High Error Level Analysis score (Potential Manipulation)")

        # 2. Deep Learning Inference
        try:
            img = Image.open(image_path).convert('RGB')
            img_t = self.transform(img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(img_t)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                top_prob, top_class = torch.max(probs, 1)
                
                predicted_class = self.classes[top_class.item()]
                confidence = top_prob.item()
                
                results["scores"]["dl_class"] = predicted_class
                results["scores"]["dl_confidence"] = float(confidence)
                
                if predicted_class != 'real':
                    results["reasons"].append(f"Model predicted: {predicted_class} ({confidence:.2f})")
        except Exception as e:
            print(f"DL Inference failed: {e}")
            results["reasons"].append("DL Model Inference Failed")

        # Final Verdict
        if len(results["reasons"]) > 0:
            results["is_fraud"] = True
            
        return results

import os
if __name__ == "__main__":
    # Test with a dummy file if exists, else just print
    detector = FraudDetector()
    print("FraudDetector initialized.")
