import argparse
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.inference import FraudDetector

def main():
    parser = argparse.ArgumentParser(description="ID Document Fraud Detection CLI")
    parser = argparse.ArgumentParser(description="ID Document Fraud Detection CLI")
    parser.add_argument("image_path", type=str, help="Path to the ID document image")
    parser.add_argument("--model", type=str, default="fraud_detection_model.pth", help="Path to the trained model")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image_path):
        print(f"Error: Image file not found at {args.image_path}")
        return

    print(f"Analyzing {args.image_path}...")
    detector = FraudDetector(model_path=args.model)
    result = detector.predict(args.image_path)
    
    print("\n--- Results ---")
    print(f"Is Fraud: {result['is_fraud']}")
    if result['is_fraud']:
        print("Reasons:")
        for reason in result['reasons']:
            print(f" - {reason}")
            
    print("\nScores:")
    for k, v in result['scores'].items():
        print(f" - {k}: {v}")

if __name__ == "__main__":
    main()
