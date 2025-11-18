#!/usr/bin/env python3
"""
Plant Disease Detection AI API
Backend:   FastAPI
Models:    YOLOv8 (Detection), EfficientNet (Classification)
Author:    Zeeshan Deshmukh (Refactored by Gemini)
"""

import uvicorn
import asyncio
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import logging
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# Import the new AI model pipeline
from model_pipeline import ModelPipeline

# --- Configuration & Logging ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# --- Load Models on Startup ---
# We load the models once when the app starts.
try:
    # This loads YOLO, EfficientNet, and the Knowledge Base
    model_pipeline = ModelPipeline()
except Exception as e:
    logger.critical(f"FATAL: Could not load models on startup: {e}")
    sys.exit(1)

# --- Initialize FastAPI App ---
app = FastAPI(
    title="Plant Disease AI API",
    version="3.0.0",
    description="Uses YOLOv8 and EfficientNet to detect and classify plant diseases."
)

# --- CORS Middleware ---
# Allows your React or JS frontend to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, change this to your frontend's domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Thread Pool Executor ---
# Runs the AI models in a separate thread to avoid blocking the API
executor = ThreadPoolExecutor(max_workers=2)

# --- API Endpoints ---

@app.get("/", response_class=HTMLResponse)
async def home():
    """
    Serves the beautiful HTML/JS frontend.
    This UI is now fully functional and calls the /analyze endpoint.
    """
    html_file_path = Path('static/index.html')
    if html_file_path.exists():
        with open(html_file_path, 'r', encoding='utf-8') as f:
            return HTMLResponse(content=f.read())
    else:
        logger.error("static/index.html not found!")
        return HTMLResponse(content="<h1>Error: Frontend not found.</h1>", status_code=500)

@app.post("/analyze")
async def analyze_plant(
    image: UploadFile = File(...),
    plant_type: str = Form(default="auto") # This is now handled by AI
):
    """
    The core AI analysis endpoint.
    Takes an image, runs it through the YOLO+EfficientNet pipeline,
    and returns detailed JSON results.
    """
    start_time = asyncio.get_event_loop().time()
    
    # Input validation
    if not image.content_type or not image.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="Invalid image file")
    
    if image.size and image.size > 20 * 1024 * 1024: # 20MB limit
        raise HTTPException(status_code=413, detail="Image too large (max 20MB)")

    try:
        image_data = await image.read()
        if len(image_data) == 0:
            raise HTTPException(status_code=400, detail="Empty image file")
            
        pil_image = Image.open(io.BytesIO(image_data)).convert('RGB')
        
        # Run the entire AI pipeline in a separate thread
        loop = asyncio.get_event_loop()
        analysis_result = await loop.run_in_executor(
            executor, model_pipeline.predict, pil_image
        )
        
        processing_time = (asyncio.get_event_loop().time() - start_time)
        
        # Add processing time to the result
        analysis_result.processing_time = processing_time
        
        logger.info(f"Analysis for {image.filename} completed in {processing_time:.2f}s")
        return analysis_result

    except Exception as e:
        logger.error(f"Analysis failed for {image.filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "3.0.0",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": model_pipeline.is_ready
    }

@app.get("/supported-data")
async def get_supported_data():
    """Returns the knowledge base and fertilizer data for the frontend."""
    return {
        "diseases": model_pipeline.disease_db.diseases,
        "fertilizers": model_pipeline.fertilizer_db.database
    }

# --- Main ---
if __name__ == "__main__":
    print("=" * 80)
    print("🌱 Starting Plant Disease AI API v3.0 (YOLO + EfficientNet)")
    print("=" * 80)
    print(f"Models loaded and ready on device: {model_pipeline.device}")
    print(f"Classifier classes: {model_pipeline.classifier.num_classes}")
    print(f"Knowledge base diseases: {len(model_pipeline.disease_db.diseases)}")
    print("\n🚀 Starting FastAPI server...")
    print(f"📱 Web interface: http://127.0.0.1:8000")
    print(f"📋 API docs: http://127.0.0.1:8000/docs")
    print("-" * 80)
    
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")