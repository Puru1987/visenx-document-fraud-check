class FraudConfig:
    # Detection Types
    ENABLE_SCREEN_DETECTION = False  # Disabled by default for training as requested
    ENABLE_PHOTOCOPY_DETECTION = True
    ENABLE_EDITED_DETECTION = True
    
    # CV Checks
    ENABLE_MOIRE_CHECK = False # Related to screen detection
    ENABLE_BLUR_CHECK = True
    ENABLE_ELA_CHECK = False

    # Thresholds
    MOIRE_PEAK_THRESHOLD = 20
    BLUR_VARIANCE_THRESHOLD = 100.0
    ELA_SCORE_THRESHOLD = 20.0 # Increased from 10.0 to reduce false positives

    @classmethod
    def get_enabled_classes(cls):
        classes = ['real']
        if cls.ENABLE_SCREEN_DETECTION:
            classes.append('screen')
        if cls.ENABLE_PHOTOCOPY_DETECTION:
            classes.append('photocopy')
        if cls.ENABLE_EDITED_DETECTION:
            classes.append('edited')
        return classes
