import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import json
from pathlib import Path
import logging
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Tuple
from functools import lru_cache

# --- THE FIX IS HERE ---
from ultralytics import YOLO
# -------------------------

# --- Database Classes (from your main.py) ---
# I've moved your database and dataclass code here
# to make `main.py` cleaner.

logger = logging.getLogger(__name__)

class FertilizerDatabase:
    """Comprehensive fertilizer database with exact product specifications"""
    def __init__(self):
        # This data is from your original file
        self.database = {
            'primary': {
                'urea': {'name': 'Urea (46-0-0)', 'composition': '46% Nitrogen', 'usage': 'Primary nitrogen source', 'rate': '100-200 kg/ha'},
                'dap': {'name': 'DAP (18-46-0)', 'composition': '18% N, 46% P2O5', 'usage': 'Phosphorus and nitrogen', 'rate': '100-150 kg/ha'},
                'mop': {'name': 'MOP (0-0-60)', 'composition': '60% K2O', 'usage': 'Primary potassium source', 'rate': '50-100 kg/ha'},
                'npm_complex': {'name': 'NPK 17:17:17', 'composition': '17% each N-P-K', 'usage': 'Balanced nutrition', 'rate': '150-250 kg/ha'},
                'npm_high_p': {'name': 'NPK 12:32:16', 'composition': '12% N, 32% P, 16% K', 'usage': 'High phosphorus for root development', 'rate': '100-200 kg/ha'},
                'npm_high_k': {'name': 'NPK 13:13:21', 'composition': '13% N, 13% P, 21% K', 'usage': 'High potassium for disease resistance', 'rate': '120-200 kg/ha'}
            },
            'micro': {
                'zinc_sulphate': {'name': 'Zinc Sulphate (21% Zn)', 'composition': '21% Zinc', 'usage': 'Zinc deficiency correction', 'rate': '25 kg/ha'},
                'ferrous_sulphate': {'name': 'Ferrous Sulphate (19% Fe)', 'composition': '19% Iron', 'usage': 'Iron deficiency correction', 'rate': '20 kg/ha'},
                'borax': {'name': 'Borax (11% B)', 'composition': '11% Boron', 'usage': 'Boron deficiency correction', 'rate': '10 kg/ha'},
                'manganese_sulphate': {'name': 'Manganese Sulphate (32% Mn)', 'composition': '32% Manganese', 'usage': 'Manganese deficiency', 'rate': '15 kg/ha'}
            },
            'organic': {
                'vermicompost': {'name': 'Vermicompost', 'composition': '1.5% N, 1% P, 1% K + organics', 'usage': 'Soil health improvement', 'rate': '2-3 tonnes/ha'},
                'fym': {'name': 'Farm Yard Manure', 'composition': '0.5% N, 0.2% P, 0.5% K + organics', 'usage': 'Long-term soil fertility', 'rate': '10-15 tonnes/ha'},
                'neem_cake': {'name': 'Neem Cake', 'composition': '5% N + neem compounds', 'usage': 'Organic nitrogen + pest control', 'rate': '200-400 kg/ha'},
                'bone_meal': {'name': 'Bone Meal', 'composition': '3% N, 20% P', 'usage': 'Slow-release phosphorus', 'rate': '100-200 kg/ha'}
            }
        }
    
    @lru_cache(maxsize=256)
    def get_fertilizer_details(self, fertilizer_keys: Tuple[str], category: str = 'primary') -> List[Dict]:
        details = []
        for key in fertilizer_keys:
            fertilizer = (self.database.get(category, {}).get(key) or 
                         self.database['primary'].get(key) or 
                         self.database['micro'].get(key) or 
                         self.database['organic'].get(key))
            if fertilizer:
                details.append(fertilizer)
            else:
                details.append({'name': key, 'composition': 'N/A', 'usage': 'N/A', 'rate': 'N/A'})
        return details

class DiseaseDatabase:
    """
    Loads and manages the knowledge base from utils/knowledge_base.json
    """
    def __init__(self, fertilizer_db: FertilizerDatabase, kb_path: str = 'utils/knowledge_base.json'):
        self.fertilizer_db = fertilizer_db
        self.kb_path = Path(kb_path)
        try:
            with open(self.kb_path, 'r') as f:
                self.kb = json.load(f)
            self.diseases = self.kb['diseases']
            self.plants = self.kb['plants']
            logger.info(f"Successfully loaded Knowledge Base from {self.kb_path}")
        except Exception as e:
            logger.error(f"Failed to load {self.kb_path}: {e}. Ensure the file exists and is valid JSON.")
            raise
    
    @lru_cache(maxsize=128)
    def get_disease_info(self, disease_key: str) -> Dict:
        """
        Gets info from the JSON knowledge base.
        Maps PlantVillage names (e.g., 'Tomato___Bacterial_spot') to your DB keys.
        """
        # 1. Handle healthy case
        if "healthy" in disease_key.lower():
            db_key = "healthy"
        else:
            # 2. Map PlantVillage name to your knowledge_base.json 'name'
            # e.g., "Tomato___Bacterial_spot" -> "Bacterial Blight"
            pv_disease_name = disease_key.split('___')[-1].replace('_', ' ')
            
            # Find the matching key in our database
            db_key = None
            for key, value in self.diseases.items():
                if value['name'].lower() == pv_disease_name.lower():
                    db_key = key
                    break
            
            if db_key is None:
                logger.warning(f"No match in knowledge base for '{pv_disease_name}'. Defaulting to 'healthy'.")
                db_key = "healthy"
                
        # 3. Get the disease info from the original JSON
        disease = self.diseases.get(db_key, self.diseases['healthy'])
        
        # 4. Populate fertilizer details
        disease_with_fertilizers = disease.copy()
        fertilizers_info = disease.get('fertilizers', {})
        
        disease_with_fertilizers['fertilizer_details'] = {
            'immediate': self.fertilizer_db.get_fertilizer_details(tuple(fertilizers_info.get('immediate', []))),
            'long_term': self.fertilizer_db.get_fertilizer_details(tuple(fertilizers_info.get('long_term', [])), 'organic'),
            'avoid': fertilizers_info.get('avoid', [])
        }
        return disease_with_fertilizers

# --- Dataclasses (from your main.py) ---
@dataclass
class BoundingBox:
    x: int
    y: int
    width: int
    height: int
    confidence: float

@dataclass
class DiseasePrediction:
    id: int
    bbox: BoundingBox
    disease: str
    confidence: float
    leaf_area: int
    plant_type: str
    symptoms: str
    treatment: str
    fertilizers: Dict[str, Any]
    schedule: str
    preventive: str
    severity: str

@dataclass
class PlantAnalysisResult:
    detected_plant_type: str
    confidence: float
    total_leaves: int
    healthy_leaves: int
    diseased_leaves: int
    predictions: List[DiseasePrediction]
    processing_time: float
    recommendations: Dict[str, Any]

# --- NEW AI MODEL CLASSES ---

class LeafDetector:
    """
    Wrapper for the YOLOv8 model to detect leaves.
    """
    def __init__(self, device: torch.device):
        self.device = device
        # We use the default yolov8n.pt.
        # For BEST results, train a custom YOLO model on a leaf dataset.
        # The 'potted plant' class (ID 58) is a decent placeholder.
        logging.info("Loading YOLOv8n detector model...")
        self.model = YOLO('yolov8n.pt') # This line caused the error, now fixed
        self.model.to(self.device)
        self.detection_class_id = 58 # COCO ID for 'potted plant'
        self.detection_class_name = "Plant"
        logging.info("YOLOv8n model loaded.")

    def detect(self, image: Image.Image) -> List[Dict[str, Any]]:
        """Detects all 'potted plant' instances in an image."""
        # Note: YOLOv8 automatically handles PIL Images
        results = self.model(image, classes=[self.detection_class_id], conf=0.3, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    detections.append({
                        'bbox_xyxy': [x1, y1, x2, y2],
                        'confidence': conf,
                        'plant_type': self.detection_class_name
                    })
        return detections

class DiseaseClassifier:
    """
    Wrapper for a trained EfficientNet model.
    """
    def __init__(self, model_path: str, class_names_path: str, device: torch.device):
        self.device = device
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        
        try:
            with open(self.class_names_path, 'r') as f:
                self.class_names = json.load(f)
            logger.info(f"Loaded {len(self.class_names)} class names from {self.class_names_path}")
        except FileNotFoundError:
            logger.warning(f"Class names file not found: {self.class_names_path}. Using fallback list.")
            # This is a fallback based on the popular PlantVillage dataset
            self.class_names = [
                'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
                'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
                'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy',
                'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
                'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
                'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
                'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
                'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight',
                'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
                'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
            ]
        
        self.num_classes = len(self.class_names)
        
        # Load pre-trained EfficientNet-B0
        logging.info("Loading EfficientNet-B0 classifier...")
        # 🚀 GPU MARKER: Using modern 'weights' param as discussed
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        
        # Replace the final layer
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, self.num_classes)
        
        # Load trained weights IF they exist
        if self.model_path.exists():
            # 🚀 GPU MARKER: Loading model weights to the correct device
            model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            logging.info(f"Loaded trained classifier weights from {self.model_path}")
        else:
            logging.warning(f"WARNING: Classifier model weights not found at {self.model_path}.")
            logging.warning("Using pre-trained EfficientNet-B0. ACCURACY WILL BE LOW.")
            logging.warning("Please train a model using 'train_model.py' for real results.")

        # 🚀 GPU MARKER: Send model to GPU
        self.model = model.to(self.device)
        self.model.eval() # Set to evaluation mode

        # Define the image transformation
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        logging.info("EfficientNet-B0 classifier loaded.")

    def classify(self, image: Image.Image) -> Tuple[str, float]:
        """Classifies a single cropped PIL image."""
        try:
            # 🚀 GPU MARKER: Send image tensor to GPU
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.model(image_tensor)
                probabilities = torch.nn.functional.softmax(output[0], dim=0)
            
            confidence, index = torch.max(probabilities, 0)
            disease_name = self.class_names[index.item()]
            
            return disease_name, float(confidence.item())
        except Exception as e:
            logger.error(f"Error during classification: {e}")
            return "healthy", 0.5

# --- Main AI Pipeline ---

class ModelPipeline:
    """
    Combines all models into a single pipeline.
    """
    def __init__(self):
        self.is_ready = False
        # 🚀 GPU MARKER: Automatically detect and use GPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        CLASSIFIER_MODEL_PATH = 'plant_disease_model.pt'
        CLASSIFIER_CLASSES_PATH = 'plant_disease_classes.json'
        
        # Load all components
        self.fertilizer_db = FertilizerDatabase()
        self.disease_db = DiseaseDatabase(self.fertilizer_db)
        self.detector = LeafDetector(device=self.device)
        self.classifier = DiseaseClassifier(
            model_path=CLASSIFIER_MODEL_PATH,
            class_names_path=CLASSIFIER_CLASSES_PATH,
            device=self.device
        )
        self.is_ready = True

    def predict(self, image: Image.Image) -> PlantAnalysisResult:
        """
        Runs the full detection and classification pipeline.
        """
        # 1. Detect all leaves/plants
        detections = self.detector.detect(image)
        
        if not detections:
            # No plants found. Classify the whole image.
            plant_type = "Unknown"
            plant_confidence = 0.5
            disease_name, disease_conf = self.classifier.classify(image)
            
            # Create a single prediction for the whole image
            img_w, img_h = image.size
            bbox = BoundingBox(x=0, y=0, width=img_w, height=img_h, confidence=0.5)
            
            # Get recommendations
            rec_info = self.disease_db.get_disease_info(disease_name)
            
            predictions = [
                DiseasePrediction(
                    id=1,
                    bbox=bbox,
                    disease=disease_name,
                    confidence=disease_conf,
                    leaf_area=img_w * img_h,
                    plant_type=plant_type,
                    symptoms=rec_info['symptoms'],
                    treatment=rec_info['treatment'],
                    fertilizers=rec_info['fertilizer_details'], # Use the pre-fetched details
                    schedule=rec_info['schedule'],
                    preventive=rec_info['preventive'],
                    severity=rec_info['severity']
                )
            ]
            
        else:
            # We found plants! Classify each one.
            predictions = []
            # Use the highest confidence detection as the "main" plant type
            main_detection = max(detections, key=lambda d: d['confidence'])
            plant_type = main_detection['plant_type']
            plant_confidence = main_detection['confidence']
            
            for i, det in enumerate(detections):
                x1, y1, x2, y2 = det['bbox_xyxy']
                
                # Crop the leaf from the original image
                leaf_crop = image.crop((x1, y1, x2, y2))
                
                # Classify the cropped leaf
                disease_name, disease_conf = self.classifier.classify(leaf_crop)
                
                # Get recommendations
                rec_info = self.disease_db.get_disease_info(disease_name)
                
                bbox = BoundingBox(
                    x=x1, y=y1, 
                    width=(x2-x1), height=(y2-y1), 
                    confidence=det['confidence']
                )
                
                predictions.append(
                    DiseasePrediction(
                        id=i + 1,
                        bbox=bbox,
                        disease=disease_name,
                        confidence=disease_conf,
                        leaf_area=bbox.width * bbox.height,
                        plant_type=plant_type,
                        symptoms=rec_info['symptoms'],
                        treatment=rec_info['treatment'],
                        fertilizers=rec_info['fertilizer_details'], # Use the pre-fetched details
                        schedule=rec_info['schedule'],
                        preventive=rec_info['preventive'],
                        severity=rec_info['severity']
                    )
                )

        # Final analysis and result generation
        total_leaves = len(predictions)
        diseased_leaves = sum(1 for p in predictions if p.severity.lower() != 'low')
        healthy_leaves = total_leaves - diseased_leaves
        
        # Generate overall recommendations (using logic from your main.py)
        recommendations = self._generate_enhanced_recommendations(predictions, plant_type)
        
        return PlantAnalysisResult(
            detected_plant_type=plant_type,
            confidence=plant_confidence,
            total_leaves=total_leaves,
            healthy_leaves=healthy_leaves,
            diseased_leaves=diseased_leaves,
            predictions=predictions,
            processing_time=0.0,  # Will be filled in by main.py
            recommendations=recommendations
        )

    # --- Recommendation Logic (from your main.py) ---
    def _generate_enhanced_recommendations(self, predictions: List[DiseasePrediction], plant_type: str) -> Dict:
        disease_counts = {}
        severity_counts = {'high': 0, 'medium': 0, 'low': 0}
        
        for pred in predictions:
            # Use the raw PlantVillage name for the summary
            disease_counts[pred.disease] = disease_counts.get(pred.disease, 0) + 1
            severity_counts[pred.severity.lower()] = severity_counts.get(pred.severity.lower(), 0) + 1
        
        priority_diseases = [pred for pred in predictions if pred.severity.lower() == 'high']
        
        immediate_fertilizers = set()
        long_term_fertilizers = set()
        avoid_fertilizers = set()
        
        for pred in predictions:
            if pred.severity.lower() != 'low':
                # Use the detailed fertilizer info
                immediate_fertilizers.update([f['name'] for f in pred.fertilizers.get('immediate', [])])
                long_term_fertilizers.update([f['name'] for f in pred.fertilizers.get('long_term', [])])
                avoid_fertilizers.update(pred.fertilizers.get('avoid', []))
        
        treatment_schedule = self._create_enhanced_treatment_schedule(predictions, plant_type)
        risk_level = self._assess_risk_level(predictions)
        health_score = self._calculate_health_score(predictions)
        
        return {
            'disease_summary': disease_counts,
            'severity_distribution': severity_counts,
            'priority_diseases': list(set(pred.disease for pred in priority_diseases)),
            'risk_level': risk_level,
            'fertilizer_plan': {
                'immediate': list(immediate_fertilizers),
                'long_term': list(long_term_fertilizers),
                'avoid': list(avoid_fertilizers)
            },
            'treatment_schedule': treatment_schedule,
            'overall_health_score': health_score,
            'action_required': len(priority_diseases) > 0,
            'monitoring_frequency': 'weekly' if len(priority_diseases) > 0 else 'bi-weekly'
        }
    
    def _assess_risk_level(self, predictions: List[DiseasePrediction]) -> str:
        high_severity_count = sum(1 for p in predictions if p.severity.lower() == 'high')
        medium_severity_count = sum(1 for p in predictions if p.severity.lower() == 'medium')
        if high_severity_count >= 2: return 'critical'
        if high_severity_count == 1 or medium_severity_count >= 3: return 'high'
        if medium_severity_count >= 1: return 'medium'
        return 'low'
    
    def _calculate_health_score(self, predictions: List[DiseasePrediction]) -> float:
        if not predictions: return 50.0
        healthy_count = sum(1 for p in predictions if p.severity.lower() == 'low')
        base_score = (healthy_count / len(predictions)) * 100
        high_severity_penalty = sum(20 for p in predictions if p.severity.lower() == 'high')
        medium_severity_penalty = sum(10 for p in predictions if p.severity.lower() == 'medium')
        final_score = max(0, base_score - high_severity_penalty - medium_severity_penalty)
        return min(final_score, 100.0)
    
    def _create_enhanced_treatment_schedule(self, predictions: List[DiseasePrediction], plant_type: str) -> List[Dict]:
        has_diseases = any(p.severity.lower() != 'low' for p in predictions)
        if not has_diseases:
            return [
                {'week': 'Week 1-2', 'primary_fertilizer': 'NPK 17:17:17 @ 100kg/ha', 'micronutrients': 'Zinc Sulphate @ 25kg/ha if needed', 'application': 'Soil Application', 'disease_treatment': 'Preventive monitoring', 'notes': 'Continue good agronomic practices'},
                {'week': 'Month 2', 'primary_fertilizer': 'Vermicompost @ 2 tonnes/ha', 'micronutrients': 'As per soil test', 'application': 'Soil Incorporation', 'disease_treatment': 'Regular inspection', 'notes': 'Soil health improvement'}
            ]
        # This is a generic schedule. In a real app, this would be customized
        # based on the *specific* diseases found.
        return [
            {'week': 'Immediate (Day 1-3)', 'primary_fertilizer': 'NPK 12:32:16 @ 50kg/ha', 'micronutrients': 'Zinc Sulphate @ 25kg/ha', 'application': 'Soil Application + Foliar Spray', 'disease_treatment': 'Begin disease-specific treatment', 'notes': 'Start treatment immediately'},
            {'week': 'Week 2-3', 'primary_fertilizer': 'MOP @ 50kg/ha', 'micronutrients': 'Ferrous Sulphate @ 20kg/ha if needed', 'application': 'Side Dressing', 'disease_treatment': 'Continue fungicide/bactericide sprays', 'notes': 'Monitor treatment effectiveness'},
            {'week': 'Week 4-5', 'primary_fertilizer': 'NPK 13:13:21 @ 75kg/ha', 'micronutrients': 'As needed', 'application': 'Foliar Application', 'disease_treatment': 'Assess response', 'notes': 'High potassium for resistance'},
            {'week': 'Week 6 onwards', 'primary_fertilizer': 'Vermicompost @ 2-3 tonnes/ha', 'micronutrients': 'Based on leaf analysis', 'application': 'Soil Incorporation', 'disease_treatment': 'Preventive sprays', 'notes': 'Long-term soil health'}
        ]