from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import shutil
import os
from src.inference import FraudDetector
import uvicorn

app = FastAPI(title="ID Document Fraud Detection API")

# Initialize detector
# Ensure model path is correct in production
MODEL_PATH = "fraud_detection_model.pth"
detector = FraudDetector(model_path=MODEL_PATH)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Save uploaded file temporarily
        temp_file = f"temp_{file.filename}"
        with open(temp_file, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Run prediction
        result = detector.predict(temp_file)
        
        # Cleanup
        os.remove(temp_file)
        
        return JSONResponse(content=result)
        
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.get("/health")
def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
