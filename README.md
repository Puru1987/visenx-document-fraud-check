# ID Document Fraud Detection System

This system detects ID document fraud using a hybrid approach of Deep Learning (MobileNetV3) and Computer Vision heuristics (FFT, LBP, ELA).

## 1. Prerequisites

Ensure you have Python installed and the dependencies set up:

```bash
pip3 install -r requirements.txt
```

## 2. Data Preparation

The system expects your training data to be organized in the `data/` directory. You need to create subdirectories for each class you want to detect.

**Directory Structure:**

```
visenx-document-fraud-check/
├── data/
│   ├── real/          # Put real ID images here
│   ├── photocopy/     # Put photocopy images here
│   ├── edited/        # Put edited/manipulated images here
│   └── screen/        # Put screen recapture images here (optional)
```

> [!NOTE]
> You only need to create folders for the classes you have enabled in `src/config.py`.

## 3. Configuration

You can control which fraud types to detect by editing `src/config.py`.

**Example `src/config.py`:**

```python
class FraudConfig:
    # Detection Types
    ENABLE_SCREEN_DETECTION = False  # Set to True if you have 'screen' data
    ENABLE_PHOTOCOPY_DETECTION = True
    ENABLE_EDITED_DETECTION = True
    
    # ...
```

*   If `ENABLE_SCREEN_DETECTION` is `False`, the model will NOT look for the `data/screen` folder and will not predict 'screen'.
*   The 'real' class is always required.

## 4. Running Training

To start the training process, run the following command from the project root:

```bash
python3 src/train.py
```

**What happens during training:**
1.  The script reads images from `data/`.
2.  It splits them into Training and Validation sets automatically.
3.  It trains the MobileNetV3 model for the configured number of epochs (default: 25).
4.  It saves the best model (highest validation accuracy) to `fraud_detection_model.pth`.

## 5. Inference

Run prediction on a single image:
```bash
python3 predict.py path/to/image.jpg
```

## 6. API Service

Start the FastAPI service:
```bash
python3 api.py
```
