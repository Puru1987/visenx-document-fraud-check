import cv2
import numpy as np
from skimage import feature
import matplotlib.pyplot as plt

def compute_fft_magnitude(image_path: str, size: tuple = (256, 256)):
    """
    Computes the FFT magnitude spectrum of an image to detect periodic patterns (Moiré).
    Args:
        image_path: Path to the input image.
        size: Resize dimensions for consistency.
    Returns:
        magnitude_spectrum: Log-scaled magnitude spectrum.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    img = cv2.resize(img, size)
    
    # Compute FFT
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-6)
    
    return magnitude_spectrum

def detect_moire_peaks(magnitude_spectrum, threshold: float = 150.0):
    """
    Detects high-frequency peaks in the FFT spectrum which indicate Moiré patterns (screen grids).
    Args:
        magnitude_spectrum: Output from compute_fft_magnitude.
        threshold: Threshold to consider a value a peak.
    Returns:
        peak_count: Number of peaks detected.
        has_moire: Boolean indicating if Moiré is likely present.
    """
    # Mask the center (DC component) as it's always high
    rows, cols = magnitude_spectrum.shape
    crow, ccol = rows // 2, cols // 2
    mask_size = 30
    magnitude_spectrum[crow-mask_size:crow+mask_size, ccol-mask_size:ccol+mask_size] = 0
    
    # Count peaks
    peaks = np.sum(magnitude_spectrum > threshold)
    has_moire = peaks > 20 # Heuristic threshold
    
    return peaks, has_moire

def compute_lbp_texture(image_path: str, radius: int = 1, n_points: int = 8):
    """
    Computes Local Binary Patterns (LBP) histogram for texture analysis.
    Paper texture vs Screen pixels have different LBP signatures.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    lbp = feature.local_binary_pattern(img, n_points, radius, method="uniform")
    (hist, _) = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), range=(0, n_points + 2))
    
    # Normalize the histogram
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    
    return hist

def error_level_analysis(image_path: str, quality: int = 90):
    """
    Performs Error Level Analysis (ELA) to detect manipulation.
    Saves the image at a specific quality and computes the difference.
    """
    original = cv2.imread(image_path)
    if original is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    # Save as temporary JPEG
    temp_path = "temp_ela.jpg"
    cv2.imwrite(temp_path, original, [cv2.IMWRITE_JPEG_QUALITY, quality])
    
    compressed = cv2.imread(temp_path)
    
    # Compute absolute difference
    diff = cv2.absdiff(original, compressed)
    
    # Enhance the difference for visualization/scoring
    scale = 20
    ela_image = diff * scale
    
    # Calculate a score based on the mean intensity of the difference
    # Manipulated regions often have higher ELA values than the rest if they were from a different source
    score = np.mean(ela_image)
    
    return ela_image, score

def check_blurriness(image_path: str, threshold: float = 100.0):
    """
    Checks if the image is blurry using the variance of Laplacian.
    Screen recaptures can sometimes be blurry or out of focus.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
        
    variance = cv2.Laplacian(img, cv2.CV_64F).var()
    is_blurry = variance < threshold
    return variance, is_blurry
