import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config import FraudConfig
from src.dataset import FraudDetectionDataset

def test_config():
    print("Testing FraudConfig...")
    print(f"Screen Detection Enabled: {FraudConfig.ENABLE_SCREEN_DETECTION}")
    
    classes = FraudConfig.get_enabled_classes()
    print(f"Enabled Classes: {classes}")
    
    if 'screen' in classes and not FraudConfig.ENABLE_SCREEN_DETECTION:
        print("FAIL: 'screen' class present but disabled in config.")
    elif 'screen' not in classes and FraudConfig.ENABLE_SCREEN_DETECTION:
        print("FAIL: 'screen' class missing but enabled in config.")
    else:
        print("PASS: Class list matches config.")

if __name__ == "__main__":
    test_config()
