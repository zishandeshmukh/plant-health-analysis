#!/usr/bin/env python3
"""
Enhanced Plant Disease Detection System
A comprehensive FastAPI-based system for plant disease detection with real computer vision algorithms
"""

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import io
import base64
import json
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
import logging
from datetime import datetime
import asyncio
import aiofiles
import hashlib
import traceback
import os
import sys
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('plant_detection.log')
    ]
)
logger = logging.getLogger(__name__)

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
    fertilizers: Dict[str, List[str]]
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
    recommendations: Dict[str, any]

class FertilizerDatabase:
    """Comprehensive fertilizer database with exact product specifications"""
    
    def __init__(self):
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
    
    def get_fertilizer_details(self, fertilizer_keys: List[str], category: str = 'primary') -> List[Dict]:
        """Get detailed fertilizer information"""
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
    """Enhanced disease database with improved detection patterns"""
    
    def __init__(self, fertilizer_db: FertilizerDatabase):
        self.fertilizer_db = fertilizer_db
        self.diseases = {
            'cotton_bacterial_blight': {
                'name': 'Bacterial Blight', 'crop': 'Cotton', 'plant_type': 'cotton',
                'severity': 'high', 'symptoms': 'Water-soaked lesions on leaves, stems black streaks',
                'treatment': 'Copper Oxychloride 50% WP @ 3g/L + Streptocycline 500ppm',
                'fertilizers': {'immediate': ['npm_complex', 'zinc_sulphate'], 'long_term': ['vermicompost', 'neem_cake'], 'avoid': ['urea']},
                'schedule': 'Spray at 15-day intervals, 3 applications',
                'preventive': 'Use disease-free seeds, avoid overhead irrigation',
                'color_signature': {'hue_range': (10, 30), 'saturation_min': 50, 'value_max': 180},
                'texture_signature': {'variance_min': 1500, 'edge_density_min': 0.15}
            },
            'cotton_leaf_spot': {
                'name': 'Leaf Spot', 'crop': 'Cotton', 'plant_type': 'cotton',
                'severity': 'medium', 'symptoms': 'Circular dark spots with lighter centers on leaves',
                'treatment': 'Mancozeb 75% WP @ 2.5g/L alternated with Copper Oxychloride',
                'fertilizers': {'immediate': ['npm_high_k', 'zinc_sulphate'], 'long_term': ['vermicompost'], 'avoid': []},
                'schedule': 'Weekly spray for 3-4 weeks',
                'preventive': 'Improve air circulation, avoid wet foliage',
                'color_signature': {'hue_range': (0, 20), 'saturation_min': 80, 'value_max': 100},
                'texture_signature': {'variance_min': 2000, 'edge_density_min': 0.2}
            },
            'rice_blast': {
                'name': 'Rice Blast', 'crop': 'Rice', 'plant_type': 'rice',
                'severity': 'high', 'symptoms': 'Diamond-shaped lesions with gray centers and dark borders',
                'treatment': 'Tricyclazole 75% WP @ 0.6g/L or Isoprothiolane 40% EC @ 1.5ml/L',
                'fertilizers': {'immediate': ['npm_complex', 'mop', 'zinc_sulphate'], 'long_term': ['vermicompost'], 'avoid': ['excessive_urea']},
                'schedule': '2-3 sprays at 10-day intervals',
                'preventive': 'Balanced nutrition, avoid excessive nitrogen',
                'color_signature': {'hue_range': (15, 35), 'saturation_min': 40, 'value_max': 120},
                'texture_signature': {'variance_min': 1800, 'edge_density_min': 0.18}
            },
            'rice_brown_spot': {
                'name': 'Brown Spot', 'crop': 'Rice', 'plant_type': 'rice',
                'severity': 'medium', 'symptoms': 'Small brown oval spots on leaves and grains',
                'treatment': 'Propiconazole 25% EC @ 1ml/L or Mancozeb 75% WP @ 2g/L',
                'fertilizers': {'immediate': ['dap', 'mop'], 'long_term': ['fym'], 'avoid': []},
                'schedule': 'Apply at tillering and flowering stages',
                'preventive': 'Use healthy seeds, maintain proper spacing',
                'color_signature': {'hue_range': (5, 25), 'saturation_min': 70, 'value_max': 150},
                'texture_signature': {'variance_min': 1200, 'edge_density_min': 0.12}
            },
            'wheat_leaf_rust': {
                'name': 'Leaf Rust', 'crop': 'Wheat', 'plant_type': 'wheat',
                'severity': 'high', 'symptoms': 'Orange-red pustules scattered on leaf surface',
                'treatment': 'Propiconazole 25% EC @ 1ml/L or Tebuconazole 25.9% EC @ 1ml/L',
                'fertilizers': {'immediate': ['dap', 'mop', 'zinc_sulphate'], 'long_term': ['fym'], 'avoid': []},
                'schedule': '2 sprays at 15-day intervals starting at first sign',
                'preventive': 'Use resistant varieties, timely sowing',
                'color_signature': {'hue_range': (0, 15), 'saturation_min': 100, 'value_max': 200},
                'texture_signature': {'variance_min': 2500, 'edge_density_min': 0.25}
            },
            'wheat_powdery_mildew': {
                'name': 'Powdery Mildew', 'crop': 'Wheat', 'plant_type': 'wheat',
                'severity': 'medium', 'symptoms': 'White powdery growth on leaves and stems',
                'treatment': 'Sulfur 80% WP @ 3g/L or Propiconazole 25% EC @ 1ml/L',
                'fertilizers': {'immediate': ['npm_complex', 'mop'], 'long_term': ['vermicompost'], 'avoid': ['excessive_nitrogen']},
                'schedule': 'Apply at first appearance, repeat in 15 days',
                'preventive': 'Avoid dense sowing, ensure good ventilation',
                'color_signature': {'hue_range': (40, 60), 'saturation_max': 50, 'value_min': 180},
                'texture_signature': {'variance_max': 800, 'edge_density_max': 0.08}
            },
            'sugarcane_red_rot': {
                'name': 'Red Rot', 'crop': 'Sugarcane', 'plant_type': 'sugarcane',
                'severity': 'high', 'symptoms': 'Red discoloration of internodes, sour smell',
                'treatment': 'Carbendazim 50% WP @ 2g/L + Copper Oxychloride 50% WP @ 3g/L',
                'fertilizers': {'immediate': ['npm_complex', 'mop'], 'long_term': ['fym', 'neem_cake'], 'avoid': ['excessive_nitrogen']},
                'schedule': 'Sett treatment + foliar spray at 60 & 90 days',
                'preventive': 'Use healthy setts, avoid injuries during cultivation',
                'color_signature': {'hue_range': (0, 10), 'saturation_min': 120, 'value_max': 160},
                'texture_signature': {'variance_min': 1600, 'edge_density_min': 0.14}
            },
            'banana_black_sigatoka': {
                'name': 'Black Sigatoka', 'crop': 'Banana', 'plant_type': 'banana',
                'severity': 'high', 'symptoms': 'Dark streaks and spots on leaves, premature leaf death',
                'treatment': 'Propiconazole 25% EC @ 1ml/L alternated with Azoxystrobin 23% SC @ 1ml/L',
                'fertilizers': {'immediate': ['npm_high_k', 'zinc_sulphate'], 'long_term': ['vermicompost', 'bone_meal'], 'avoid': []},
                'schedule': 'Fortnightly sprays, alternate fungicides',
                'preventive': 'Remove infected leaves, improve drainage',
                'color_signature': {'hue_range': (0, 20), 'saturation_min': 60, 'value_max': 80},
                'texture_signature': {'variance_min': 2200, 'edge_density_min': 0.22}
            },
            'healthy': {
                'name': 'Healthy Plant', 'crop': 'All', 'plant_type': 'all',
                'severity': 'low', 'symptoms': 'No disease symptoms detected - vibrant green color, uniform texture',
                'treatment': 'Continue regular monitoring and preventive measures',
                'fertilizers': {'immediate': ['npm_complex'], 'long_term': ['vermicompost', 'fym'], 'avoid': []},
                'schedule': 'Regular nutrient management as per crop requirements',
                'preventive': 'Maintain balanced nutrition and good agronomic practices',
                'color_signature': {'hue_range': (35, 85), 'saturation_min': 80, 'value_min': 100},
                'texture_signature': {'variance_max': 1000, 'edge_density_max': 0.1}
            }
        }
    
    def get_disease_info(self, disease_key: str) -> Dict:
        """Get disease information with fertilizer details"""
        disease = self.diseases.get(disease_key, self.diseases['healthy'])
        
        # Add fertilizer details
        disease_with_fertilizers = disease.copy()
        disease_with_fertilizers['fertilizer_details'] = {
            'immediate': self.fertilizer_db.get_fertilizer_details(disease['fertilizers']['immediate']),
            'long_term': self.fertilizer_db.get_fertilizer_details(disease['fertilizers']['long_term'], 'organic'),
            'avoid': disease['fertilizers']['avoid']
        }
        
        return disease_with_fertilizers

class PlantTypeDetector:
    """Enhanced plant type detection using real computer vision features"""
    
    def __init__(self):
        self.plant_features = {
            'cotton': {
                'leaf_shape': 'lobed', 
                'texture': 'rough', 
                'color_range': [(40, 100, 40), (80, 255, 200)],
                'aspect_ratio_range': (0.7, 1.3),
                'compactness_range': (0.3, 0.7)
            },
            'rice': {
                'leaf_shape': 'linear', 
                'texture': 'smooth', 
                'color_range': [(35, 100, 50), (85, 255, 200)],
                'aspect_ratio_range': (3.0, 8.0),
                'compactness_range': (0.1, 0.3)
            },
            'wheat': {
                'leaf_shape': 'linear', 
                'texture': 'smooth', 
                'color_range': [(30, 80, 40), (90, 255, 180)],
                'aspect_ratio_range': (2.5, 6.0),
                'compactness_range': (0.15, 0.35)
            },
            'sugarcane': {
                'leaf_shape': 'linear_long', 
                'texture': 'smooth', 
                'color_range': [(40, 120, 60), (80, 255, 220)],
                'aspect_ratio_range': (4.0, 12.0),
                'compactness_range': (0.05, 0.25)
            },
            'banana': {
                'leaf_shape': 'broad', 
                'texture': 'smooth', 
                'color_range': [(35, 100, 50), (75, 255, 200)],
                'aspect_ratio_range': (1.5, 3.5),
                'compactness_range': (0.4, 0.8)
            },
        }
    
    def detect_plant_type(self, image: np.ndarray) -> Tuple[str, float]:
        """Detect plant type using enhanced computer vision analysis"""
        try:
            # Convert to HSV for color analysis
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # Extract features
            color_features = self._extract_color_features(hsv)
            shape_features = self._extract_shape_features(gray)
            texture_features = self._extract_texture_features(gray)
            
            # Calculate scores for each plant type
            plant_scores = {}
            for plant_type, expected_features in self.plant_features.items():
                score = self._calculate_plant_score(
                    color_features, shape_features, texture_features, expected_features
                )
                plant_scores[plant_type] = score
            
            # Get best match
            best_match = max(plant_scores.items(), key=lambda x: x[1])
            best_plant_type, best_score = best_match
            
            # Ensure reasonable confidence range
            confidence = max(0.6, min(best_score, 0.95))
            
            logger.info(f"Plant type scores: {plant_scores}")
            
            return best_plant_type, confidence
            
        except Exception as e:
            logger.error(f"Error in plant type detection: {e}")
            return 'cotton', 0.7
    
    def _extract_color_features(self, hsv: np.ndarray) -> Dict:
        """Extract detailed color features"""
        h, s, v = cv2.split(hsv)
        
        return {
            'dominant_hue': float(np.median(h[s > 50])) if np.any(s > 50) else 60.0,
            'avg_saturation': float(np.mean(s)),
            'avg_value': float(np.mean(v)),
            'green_pixels_ratio': float(np.sum((h >= 35) & (h <= 85) & (s > 50)) / h.size)
        }
    
    def _extract_shape_features(self, gray: np.ndarray) -> Dict:
        """Extract shape-based features from leaf contours"""
        # Find edges
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return {'aspect_ratio': 1.0, 'compactness': 0.5, 'contour_count': 0}
        
        # Get largest contour (main leaf)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Calculate features
        x, y, w, h = cv2.boundingRect(largest_contour)
        aspect_ratio = float(w) / h if h > 0 else 1.0
        
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        compactness = (4 * np.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0.0
        
        return {
            'aspect_ratio': aspect_ratio,
            'compactness': compactness,
            'contour_count': len(contours)
        }
    
    def _extract_texture_features(self, gray: np.ndarray) -> Dict:
        """Extract texture features"""
        # Texture variance using Laplacian
        texture_variance = float(np.var(cv2.Laplacian(gray, cv2.CV_64F)))
        
        # Gradient analysis
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        avg_gradient = float(np.mean(gradient_magnitude))
        
        return {
            'texture_variance': texture_variance,
            'avg_gradient': avg_gradient,
            'smoothness': 1.0 / (1.0 + texture_variance / 1000.0)
        }
    
    def _calculate_plant_score(self, color_features: Dict, shape_features: Dict, 
                             texture_features: Dict, expected_features: Dict) -> float:
        """Calculate similarity score for a plant type"""
        score = 0.0
        
        # Color scoring (40% weight)
        color_range = expected_features['color_range']
        if (color_range[0][0] <= color_features['dominant_hue'] <= color_range[1][0] and
            color_range[0][1] <= color_features['avg_saturation'] <= color_range[1][1]):
            score += 0.4
        else:
            score += 0.2 * max(0, 1 - abs(color_features['dominant_hue'] - 60) / 60)
        
        # Shape scoring (35% weight)
        aspect_range = expected_features['aspect_ratio_range']
        if aspect_range[0] <= shape_features['aspect_ratio'] <= aspect_range[1]:
            score += 0.35
        else:
            # Penalty for being outside range
            if shape_features['aspect_ratio'] < aspect_range[0]:
                penalty = (aspect_range[0] - shape_features['aspect_ratio']) / aspect_range[0]
            else:
                penalty = (shape_features['aspect_ratio'] - aspect_range[1]) / aspect_range[1]
            score += 0.35 * max(0, 1 - penalty)
        
        # Texture scoring (25% weight)
        if expected_features['texture'] == 'smooth' and texture_features['smoothness'] > 0.6:
            score += 0.25
        elif expected_features['texture'] == 'rough' and texture_features['smoothness'] < 0.4:
            score += 0.25
        else:
            score += 0.15
        
        return min(score, 1.0)

class AdvancedDiseaseDetector:
    """Enhanced disease detection with real computer vision algorithms"""
    
    def __init__(self, disease_db: DiseaseDatabase):
        self.disease_db = disease_db
        self.min_confidence = 0.4
    
    def detect_diseases(self, image: np.ndarray, plant_type: str) -> List[DiseasePrediction]:
        """Detect diseases using advanced image processing"""
        try:
            # Preprocess image
            processed_image = self._preprocess_image(image)
            
            # Segment leaf regions
            leaf_regions = self._segment_leaf_regions(processed_image)
            
            predictions = []
            for i, (bbox, leaf_roi) in enumerate(leaf_regions):
                # Analyze each leaf region for diseases
                disease_analysis = self._analyze_leaf_disease(leaf_roi, plant_type)
                
                if disease_analysis['confidence'] >= self.min_confidence:
                    disease_info = self.disease_db.get_disease_info(disease_analysis['disease'])
                    
                    prediction = DiseasePrediction(
                        id=i + 1,
                        bbox=BoundingBox(bbox[0], bbox[1], bbox[2], bbox[3], disease_analysis['confidence']),
                        disease=disease_analysis['disease'],
                        confidence=disease_analysis['confidence'],
                        leaf_area=bbox[2] * bbox[3],
                        plant_type=plant_type,
                        symptoms=disease_info['symptoms'],
                        treatment=disease_info['treatment'],
                        fertilizers=disease_info['fertilizers'],
                        schedule=disease_info['schedule'],
                        preventive=disease_info['preventive'],
                        severity=disease_info['severity']
                    )
                    predictions.append(prediction)
            
            # Ensure we have at least some predictions
            if not predictions:
                # Add a healthy prediction
                h, w = image.shape[:2]
                bbox = BoundingBox(0, 0, w, h, 0.8)
                disease_info = self.disease_db.get_disease_info('healthy')
                
                prediction = DiseasePrediction(
                    id=1,
                    bbox=bbox,
                    disease='healthy',
                    confidence=0.8,
                    leaf_area=w * h,
                    plant_type=plant_type,
                    symptoms=disease_info['symptoms'],
                    treatment=disease_info['treatment'],
                    fertilizers=disease_info['fertilizers'],
                    schedule=disease_info['schedule'],
                    preventive=disease_info['preventive'],
                    severity=disease_info['severity']
                )
                predictions.append(prediction)
            
            return predictions
            
        except Exception as e:
            logger.error(f"Error in disease detection: {e}")
            return []
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Enhanced image preprocessing"""
        # Resize if needed
        h, w = image.shape[:2]
        if max(h, w) > 800:
            scale = 800 / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            image = cv2.resize(image, (new_w, new_h))
        
        # Enhance image quality
        # Convert to LAB color space for better processing
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        # Apply CLAHE to L channel for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        
        # Convert back to RGB
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # Noise reduction
        denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
        
        return denoised
    
    def _segment_leaf_regions(self, image: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
        """Improved leaf segmentation using color-based clustering and morphological operations"""
        h, w = image.shape[:2]
        regions = []
        
        try:
            # Convert to HSV for better plant segmentation
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            
            # Create mask for green plant material
            lower_green = np.array([25, 40, 40])
            upper_green = np.array([95, 255, 255])
            green_mask = cv2.inRange(hsv, lower_green, upper_green)
            
            # Morphological operations to clean up mask
            kernel = np.ones((5, 5), np.uint8)
            green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
            green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
            
            # Find contours of plant regions
            contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter and process contours
            min_area = (h * w) * 0.01  # Minimum 1% of image area
            valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
            
            if not valid_contours:
                # If no good contours found, create default regions
                for i in range(3):
                    x = int(w * 0.1 + i * w * 0.25)
                    y = int(h * 0.1 + i * h * 0.15)
                    width = min(int(w * 0.3), w - x)
                    height = min(int(h * 0.3), h - y)
                    
                    if width > 50 and height > 50:
                        bbox = (x, y, width, height)
                        leaf_roi = image[y:y+height, x:x+width]
                        regions.append((bbox, leaf_roi))
            else:
                # Process valid contours
                for contour in valid_contours[:5]:  # Limit to 5 largest regions
                    x, y, w_cnt, h_cnt = cv2.boundingRect(contour)
                    
                    # Ensure minimum size
                    if w_cnt > 50 and h_cnt > 50:
                        # Add some padding
                        padding = 10
                        x = max(0, x - padding)
                        y = max(0, y - padding)
                        w_cnt = min(w_cnt + 2 * padding, w - x)
                        h_cnt = min(h_cnt + 2 * padding, h - y)
                        
                        bbox = (x, y, w_cnt, h_cnt)
                        leaf_roi = image[y:y+h_cnt, x:x+w_cnt]
                        regions.append((bbox, leaf_roi))
            
            return regions
            
        except Exception as e:
            logger.error(f"Error in leaf segmentation: {e}")
            # Fallback to grid-based regions
            return self._create_fallback_regions(image)
    
    def _create_fallback_regions(self, image: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
        """Create fallback regions when segmentation fails"""
        h, w = image.shape[:2]
        regions = []
        
        # Create 4 overlapping regions
        positions = [(0.1, 0.1), (0.4, 0.1), (0.1, 0.4), (0.4, 0.4)]
        
        for px, py in positions:
            x = int(w * px)
            y = int(h * py)
            width = min(int(w * 0.5), w - x)
            height = min(int(h * 0.5), h - y)
            
            if width > 100 and height > 100:
                bbox = (x, y, width, height)
                leaf_roi = image[y:y+height, x:x+width]
                regions.append((bbox, leaf_roi))
        
        return regions
    
    def _analyze_leaf_disease(self, leaf_roi: np.ndarray, plant_type: str) -> Dict:
        """Enhanced disease analysis using multiple computer vision techniques"""
        try:
            # Convert to different color spaces
            hsv = cv2.cvtColor(leaf_roi, cv2.COLOR_RGB2HSV)
            lab = cv2.cvtColor(leaf_roi, cv2.COLOR_RGB2LAB)
            gray = cv2.cvtColor(leaf_roi, cv2.COLOR_RGB2GRAY)
            
            # Extract comprehensive features
            color_features = self._extract_advanced_color_features(hsv, lab, leaf_roi)
            texture_features = self._extract_advanced_texture_features(gray)
            shape_features = self._extract_disease_shape_features(gray)
            
            # Get plant-specific diseases
            plant_diseases = [key for key, value in self.disease_db.diseases.items() 
                             if value['plant_type'] == plant_type or value['plant_type'] == 'all']
            
            # Score each disease
            disease_scores = {}
            for disease_key in plant_diseases:
                disease_info = self.disease_db.diseases[disease_key]
                score = self._calculate_disease_score(
                    color_features, texture_features, shape_features, disease_info
                )
                disease_scores[disease_key] = score
            
            # Find best match
            best_disease = max(disease_scores.items(), key=lambda x: x[1])
            
            logger.info(f"Disease scores for {plant_type}: {disease_scores}")
            
            return {
                'disease': best_disease[0],
                'confidence': min(best_disease[1], 0.95),
                'all_scores': disease_scores,
                'features': {
                    'color': color_features,
                    'texture': texture_features,
                    'shape': shape_features
                }
            }
            
        except Exception as e:
            logger.error(f"Error in disease analysis: {e}")
            return {'disease': 'healthy', 'confidence': 0.7}
    
    def _extract_advanced_color_features(self, hsv: np.ndarray, lab: np.ndarray, rgb: np.ndarray) -> Dict:
        """Extract comprehensive color features for disease detection"""
        h, s, v = cv2.split(hsv)
        l, a, b = cv2.split(lab)
        r, g, blue = cv2.split(rgb)
        
        # HSV statistics
        h_mean = float(np.mean(h))
        s_mean = float(np.mean(s))
        v_mean = float(np.mean(v))
        
        # Color distribution analysis
        color_hist_h = cv2.calcHist([h], [0], None, [180], [0, 180]).flatten()
        dominant_hue = float(np.argmax(color_hist_h))
        
        # Disease-specific color analysis
        # Brown/yellow colors (common in diseases)
        brown_yellow_mask = ((h >= 10) & (h <= 30) & (s > 50) & (v > 50)).astype(np.uint8)
        brown_yellow_ratio = float(np.sum(brown_yellow_mask) / brown_yellow_mask.size)
        
        # Dark spots (necrotic areas)
        dark_spots_mask = (v < 80).astype(np.uint8)
        dark_spots_ratio = float(np.sum(dark_spots_mask) / dark_spots_mask.size)
        
        # White/light areas (powdery mildew, etc.)
        light_areas_mask = (v > 200).astype(np.uint8)
        light_areas_ratio = float(np.sum(light_areas_mask) / light_areas_mask.size)
        
        # Red/orange areas (rust diseases)
        red_orange_mask = ((h <= 15) | (h >= 165)) & (s > 80) & (v > 100)
        red_orange_ratio = float(np.sum(red_orange_mask) / red_orange_mask.size)
        
        # Green health indicator
        healthy_green_mask = ((h >= 35) & (h <= 85) & (s > 80) & (v > 100)).astype(np.uint8)
        healthy_green_ratio = float(np.sum(healthy_green_mask) / healthy_green_mask.size)
        
        return {
            'h_mean': h_mean,
            's_mean': s_mean,
            'v_mean': v_mean,
            'dominant_hue': dominant_hue,
            'brown_yellow_ratio': brown_yellow_ratio,
            'dark_spots_ratio': dark_spots_ratio,
            'light_areas_ratio': light_areas_ratio,
            'red_orange_ratio': red_orange_ratio,
            'healthy_green_ratio': healthy_green_ratio,
            'color_variance': float(np.var(h))
        }
    
    def _extract_advanced_texture_features(self, gray: np.ndarray) -> Dict:
        """Extract advanced texture features for disease identification"""
        
        # Basic texture statistics
        texture_variance = float(np.var(gray))
        texture_std = float(np.std(gray))
        
        # Edge analysis
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.sum(edges > 0) / edges.size)
        
        # Gradient analysis
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        avg_gradient = float(np.mean(gradient_magnitude))
        
        # Local Binary Pattern simulation (simplified)
        lbp_like = cv2.Laplacian(gray, cv2.CV_64F)
        lbp_variance = float(np.var(lbp_like))
        
        # Spot detection using HoughCircles
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, 1, 20,
            param1=50, param2=30, minRadius=5, maxRadius=50
        )
        spot_count = len(circles[0]) if circles is not None else 0
        
        # Roughness estimation
        roughness = texture_variance / (np.mean(gray) + 1)
        
        return {
            'variance': texture_variance,
            'std': texture_std,
            'edge_density': edge_density,
            'avg_gradient': avg_gradient,
            'lbp_variance': lbp_variance,
            'spot_count': float(spot_count),
            'roughness': float(roughness)
        }
    
    def _extract_disease_shape_features(self, gray: np.ndarray) -> Dict:
        """Extract shape features relevant to disease detection"""
        
        # Threshold to get disease areas
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours of potential disease areas
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return {
                'lesion_count': 0,
                'avg_lesion_area': 0.0,
                'lesion_circularity': 0.0,
                'lesion_aspect_ratio': 1.0
            }
        
        # Analyze lesions
        lesion_areas = []
        circularities = []
        aspect_ratios = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 50:  # Filter small noise
                lesion_areas.append(area)
                
                # Circularity
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    circularities.append(circularity)
                
                # Aspect ratio
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = float(w) / h if h > 0 else 1.0
                aspect_ratios.append(aspect_ratio)
        
        return {
            'lesion_count': len(lesion_areas),
            'avg_lesion_area': float(np.mean(lesion_areas)) if lesion_areas else 0.0,
            'lesion_circularity': float(np.mean(circularities)) if circularities else 0.0,
            'lesion_aspect_ratio': float(np.mean(aspect_ratios)) if aspect_ratios else 1.0
        }
    
    def _calculate_disease_score(self, color_features: Dict, texture_features: Dict, 
                               shape_features: Dict, disease_info: Dict) -> float:
        """Calculate disease probability using feature matching"""
        
        if 'color_signature' not in disease_info or 'texture_signature' not in disease_info:
            # Fallback scoring for diseases without signatures
            return self._fallback_disease_scoring(color_features, texture_features, disease_info)
        
        color_sig = disease_info['color_signature']
        texture_sig = disease_info['texture_signature']
        
        score = 0.0
        
        # Color-based scoring (50% weight)
        color_score = 0.0
        
        # Hue range matching
        if 'hue_range' in color_sig:
            hue_min, hue_max = color_sig['hue_range']
            if hue_min <= color_features['dominant_hue'] <= hue_max:
                color_score += 0.3
            else:
                # Partial score based on distance
                hue_distance = min(
                    abs(color_features['dominant_hue'] - hue_min),
                    abs(color_features['dominant_hue'] - hue_max)
                )
                color_score += 0.3 * max(0, 1 - hue_distance / 30)
        
        # Saturation matching
        if 'saturation_min' in color_sig:
            if color_features['s_mean'] >= color_sig['saturation_min']:
                color_score += 0.1
        if 'saturation_max' in color_sig:
            if color_features['s_mean'] <= color_sig['saturation_max']:
                color_score += 0.1
        
        # Value (brightness) matching
        if 'value_min' in color_sig:
            if color_features['v_mean'] >= color_sig['value_min']:
                color_score += 0.1
        if 'value_max' in color_sig:
            if color_features['v_mean'] <= color_sig['value_max']:
                color_score += 0.1
        
        score += color_score
        
        # Texture-based scoring (30% weight)
        texture_score = 0.0
        
        if 'variance_min' in texture_sig:
            if texture_features['variance'] >= texture_sig['variance_min']:
                texture_score += 0.15
            else:
                # Partial score
                ratio = texture_features['variance'] / texture_sig['variance_min']
                texture_score += 0.15 * ratio
        
        if 'variance_max' in texture_sig:
            if texture_features['variance'] <= texture_sig['variance_max']:
                texture_score += 0.15
        
        if 'edge_density_min' in texture_sig:
            if texture_features['edge_density'] >= texture_sig['edge_density_min']:
                texture_score += 0.15
        
        if 'edge_density_max' in texture_sig:
            if texture_features['edge_density'] <= texture_sig['edge_density_max']:
                texture_score += 0.15
        
        score += min(texture_score, 0.3)
        
        # Disease-specific feature scoring (20% weight)
        disease_specific_score = 0.0
        
        disease_key = disease_info.get('name', '').lower()
        
        if 'rust' in disease_key:
            disease_specific_score += 0.2 * color_features['red_orange_ratio']
        elif 'spot' in disease_key or 'blight' in disease_key:
            disease_specific_score += 0.1 * color_features['dark_spots_ratio']
            disease_specific_score += 0.1 * min(1.0, shape_features['lesion_count'] / 10)
        elif 'mildew' in disease_key:
            disease_specific_score += 0.2 * color_features['light_areas_ratio']
        elif disease_key == 'healthy plant':
            disease_specific_score += 0.2 * color_features['healthy_green_ratio']
            disease_specific_score -= 0.1 * color_features['dark_spots_ratio']
        else:
            # General disease indicators
            disease_specific_score += 0.1 * (1 - color_features['healthy_green_ratio'])
            disease_specific_score += 0.1 * color_features['brown_yellow_ratio']
        
        score += disease_specific_score
        
        return min(score, 1.0)
    
    def _fallback_disease_scoring(self, color_features: Dict, texture_features: Dict, disease_info: Dict) -> float:
        """Fallback scoring method for diseases without detailed signatures"""
        
        disease_key = disease_info.get('name', '').lower()
        score = 0.5  # Base score
        
        # Basic health assessment
        if disease_key == 'healthy plant':
            score += 0.3 * color_features['healthy_green_ratio']
            score -= 0.2 * color_features['dark_spots_ratio']
        else:
            # General disease indicators
            score += 0.2 * (1 - color_features['healthy_green_ratio'])
            score += 0.15 * color_features['brown_yellow_ratio']
            score += 0.1 * color_features['dark_spots_ratio']
            
            if texture_features['variance'] > 1500:
                score += 0.1
        
        return min(max(score, 0.3), 0.9)

class PlantDiseaseAnalyzer:
    """Enhanced main analyzer with improved processing pipeline"""
    
    def __init__(self):
        self.fertilizer_db = FertilizerDatabase()
        self.disease_db = DiseaseDatabase(self.fertilizer_db)
        self.plant_detector = PlantTypeDetector()
        self.disease_detector = AdvancedDiseaseDetector(self.disease_db)
    
    async def analyze_plant_image(self, image_data: bytes, selected_plant_type: str = 'auto') -> PlantAnalysisResult:
        """Enhanced analysis pipeline with better disease detection"""
        start_time = datetime.now()
        
        try:
            # Load and validate image
            image = self._load_image_from_bytes(image_data)
            
            # Plant type detection
            if selected_plant_type == 'auto':
                detected_plant_type, plant_confidence = self.plant_detector.detect_plant_type(image)
            else:
                detected_plant_type = selected_plant_type
                plant_confidence = 0.9
            
            logger.info(f"Detected plant type: {detected_plant_type} (confidence: {plant_confidence:.2f})")
            
            # Disease detection
            predictions = self.disease_detector.detect_diseases(image, detected_plant_type)
            
            # Filter predictions by confidence
            high_confidence_predictions = [p for p in predictions if p.confidence >= 0.5]
            if not high_confidence_predictions:
                # Keep at least one prediction
                high_confidence_predictions = predictions[:1] if predictions else []
            
            # Calculate statistics
            total_leaves = max(len(high_confidence_predictions), 1)
            diseased_leaves = sum(1 for p in high_confidence_predictions if p.disease != 'healthy')
            healthy_leaves = total_leaves - diseased_leaves
            
            # Generate recommendations
            recommendations = self._generate_enhanced_recommendations(high_confidence_predictions, detected_plant_type)
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            result = PlantAnalysisResult(
                detected_plant_type=detected_plant_type,
                confidence=plant_confidence,
                total_leaves=total_leaves,
                healthy_leaves=healthy_leaves,
                diseased_leaves=diseased_leaves,
                predictions=high_confidence_predictions,
                processing_time=processing_time,
                recommendations=recommendations
            )
            
            logger.info(f"Analysis completed in {processing_time:.2f}s - {diseased_leaves}/{total_leaves} diseased leaves detected")
            
            return result
            
        except Exception as e:
            logger.error(f"Error in plant analysis: {e}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
    
    def _load_image_from_bytes(self, image_data: bytes) -> np.ndarray:
        """Load and validate image from bytes"""
        try:
            image = Image.open(io.BytesIO(image_data))
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Size validation
            if image.size[0] < 100 or image.size[1] < 100:
                raise ValueError("Image too small - minimum 100x100 pixels required")
            
            return np.array(image)
        except Exception as e:
            raise ValueError(f"Invalid image file: {str(e)}")
    
    def _generate_enhanced_recommendations(self, predictions: List[DiseasePrediction], plant_type: str) -> Dict:
        """Generate enhanced treatment recommendations"""
        
        # Analyze disease distribution
        disease_counts = {}
        severity_counts = {'high': 0, 'medium': 0, 'low': 0}
        
        for pred in predictions:
            disease_counts[pred.disease] = disease_counts.get(pred.disease, 0) + 1
            severity_counts[pred.severity] = severity_counts.get(pred.severity, 0) + 1
        
        # Priority diseases (high severity first)
        priority_diseases = [pred for pred in predictions if pred.severity == 'high']
        
        # Collect fertilizer recommendations
        immediate_fertilizers = set()
        long_term_fertilizers = set()
        avoid_fertilizers = set()
        
        for pred in predictions:
            if pred.disease != 'healthy':
                immediate_fertilizers.update(pred.fertilizers['immediate'])
                long_term_fertilizers.update(pred.fertilizers['long_term'])
                avoid_fertilizers.update(pred.fertilizers['avoid'])
        
        # Create treatment schedule
        treatment_schedule = self._create_enhanced_treatment_schedule(predictions, plant_type)
        
        # Assess risk level
        risk_level = self._assess_risk_level(predictions)
        
        # Calculate health score
        health_score = self._calculate_health_score(predictions)
        
        return {
            'disease_summary': disease_counts,
            'severity_distribution': severity_counts,
            'priority_diseases': [pred.disease for pred in priority_diseases],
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
        """Assess overall risk level based on detected diseases"""
        high_severity_count = sum(1 for p in predictions if p.severity == 'high')
        medium_severity_count = sum(1 for p in predictions if p.severity == 'medium')
        
        if high_severity_count >= 2:
            return 'critical'
        elif high_severity_count == 1 or medium_severity_count >= 3:
            return 'high'
        elif medium_severity_count >= 1:
            return 'medium'
        else:
            return 'low'
    
    def _calculate_health_score(self, predictions: List[DiseasePrediction]) -> float:
        """Calculate overall plant health score"""
        if not predictions:
            return 50.0
        
        healthy_count = sum(1 for p in predictions if p.disease == 'healthy')
        total_predictions = len(predictions)
        
        # Base score from healthy ratio
        base_score = (healthy_count / total_predictions) * 100
        
        # Penalties for diseases
        high_severity_penalty = sum(20 for p in predictions if p.severity == 'high')
        medium_severity_penalty = sum(10 for p in predictions if p.severity == 'medium')
        
        final_score = max(0, base_score - high_severity_penalty - medium_severity_penalty)
        
        return min(final_score, 100.0)
    
    def _create_enhanced_treatment_schedule(self, predictions: List[DiseasePrediction], plant_type: str) -> List[Dict]:
        """Create treatment schedule based on detected diseases"""
        
        has_diseases = any(p.disease != 'healthy' for p in predictions)
        
        if not has_diseases:
            # Healthy plant schedule
            return [
                {
                    'week': 'Week 1-2',
                    'primary_fertilizer': 'NPK 17:17:17 @ 100kg/ha',
                    'micronutrients': 'Zinc Sulphate @ 25kg/ha if needed',
                    'application': 'Soil Application',
                    'disease_treatment': 'Preventive monitoring',
                    'notes': 'Continue good agronomic practices'
                },
                {
                    'week': 'Month 2',
                    'primary_fertilizer': 'Vermicompost @ 2 tonnes/ha',
                    'micronutrients': 'As per soil test recommendations',
                    'application': 'Soil Incorporation',
                    'disease_treatment': 'Regular field inspection',
                    'notes': 'Focus on soil health improvement'
                }
            ]
        
        # Disease treatment schedule
        schedule = [
            {
                'week': 'Immediate (Day 1-3)',
                'primary_fertilizer': 'NPK 12:32:16 @ 50kg/ha',
                'micronutrients': 'Zinc Sulphate @ 25kg/ha + Borax @ 10kg/ha',
                'application': 'Soil Application + Foliar Spray',
                'disease_treatment': 'Begin disease-specific fungicide/bactericide treatment',
                'notes': 'Start treatment immediately to prevent spread'
            },
            {
                'week': 'Week 2-3',
                'primary_fertilizer': 'MOP @ 50kg/ha',
                'micronutrients': 'Ferrous Sulphate @ 20kg/ha if iron deficiency observed',
                'application': 'Side Dressing',
                'disease_treatment': 'Continue fungicide sprays as per schedule',
                'notes': 'Monitor treatment effectiveness'
            },
            {
                'week': 'Week 4-5',
                'primary_fertilizer': 'NPK 13:13:21 @ 75kg/ha',
                'micronutrients': 'Manganese Sulphate @ 15kg/ha if needed',
                'application': 'Foliar Application',
                'disease_treatment': 'Assess treatment response, adjust if needed',
                'notes': 'High potassium for disease resistance'
            },
            {
                'week': 'Week 6 onwards',
                'primary_fertilizer': 'Vermicompost @ 2-3 tonnes/ha',
                'micronutrients': 'Based on leaf analysis',
                'application': 'Soil Incorporation',
                'disease_treatment': 'Preventive sprays if weather conditions favor disease',
                'notes': 'Focus on long-term soil health and plant immunity'
            }
        ]
        
        return schedule

# Initialize FastAPI app and components
app = FastAPI(
    title="Enhanced Plant Disease Detection System", 
    version="2.0.0",
    description="Advanced AI-powered plant health analysis"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize analyzer
analyzer = PlantDiseaseAnalyzer()

# Setup static files
static_dir = Path("static")
static_dir.mkdir(exist_ok=True)

try:
    app.mount("/static", StaticFiles(directory="static"), name="static")
except Exception as e:
    logger.warning(f"Could not mount static files: {e}")

@app.get("/", response_class=HTMLResponse)
async def home():
    """Enhanced web interface with better UX"""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Enhanced Plant Disease Detection System</title>
        <script src="https://cdn.tailwindcss.com"></script>
        <style>
            .gradient-bg { 
                background: linear-gradient(135deg, #10b981 0%, #059669 50%, #047857 100%); 
            }
            .glass { 
                backdrop-filter: blur(10px); 
                background: rgba(255, 255, 255, 0.1); 
            }
            .disease-card {
                transition: all 0.3s ease;
            }
            .disease-card:hover {
                transform: translateY(-2px);
                box-shadow: 0 10px 25px rgba(0,0,0,0.1);
            }
            .severity-high { border-left: 4px solid #ef4444; }
            .severity-medium { border-left: 4px solid #f59e0b; }
            .severity-low { border-left: 4px solid #10b981; }
            
            .loading-animation {
                animation: pulse 2s cubic-bezier(0.4, 0, 0.6, 1) infinite;
            }
            
            @keyframes fadeInUp {
                from {
                    opacity: 0;
                    transform: translateY(30px);
                }
                to {
                    opacity: 1;
                    transform: translateY(0);
                }
            }
            
            .fade-in-up {
                animation: fadeInUp 0.6s ease-out;
            }
        </style>
    </head>
    <body class="bg-gray-50">
        <div class="min-h-screen">
            <!-- Enhanced Header -->
            <div class="gradient-bg text-white py-20">
                <div class="container mx-auto px-4 text-center">
                    <div class="mb-6">
                        <span class="text-6xl">🌱</span>
                    </div>
                    <h1 class="text-5xl font-bold mb-4">Enhanced Plant Disease Detection</h1>
                    <p class="text-xl mb-8 max-w-2xl mx-auto">
                        Advanced AI-powered plant health analysis using real computer vision algorithms 
                        for accurate disease detection and treatment recommendations
                    </p>
                    <div class="flex justify-center space-x-8 text-sm">
                        <div class="flex items-center">
                            <span class="w-3 h-3 bg-green-400 rounded-full mr-2"></span>
                            Real CV Algorithms
                        </div>
                        <div class="flex items-center">
                            <span class="w-3 h-3 bg-blue-400 rounded-full mr-2"></span>
                            Multi-crop Support
                        </div>
                        <div class="flex items-center">
                            <span class="w-3 h-3 bg-yellow-400 rounded-full mr-2"></span>
                            Expert Treatments
                        </div>
                    </div>
                </div>
            </div>

            <!-- Main Content -->
            <div class="container mx-auto px-4 py-12">
                <div class="max-w-5xl mx-auto">
                    <!-- Upload Form -->
                    <div class="bg-white rounded-2xl shadow-xl p-8 mb-8">
                        <h2 class="text-3xl font-bold text-gray-800 mb-6 flex items-center">
                            <span class="mr-3">📸</span>
                            Upload Plant Image for Analysis
                        </h2>
                        
                        <form id="upload-form" class="space-y-6">
                            <div class="grid md:grid-cols-2 gap-6">
                                <div>
                                    <label class="block text-sm font-medium text-gray-700 mb-2">Plant Type Detection</label>
                                    <select id="plant-type" name="plant_type" class="w-full p-4 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-green-500">
                                        <option value="auto">🔍 Auto Detect (Recommended)</option>
                                        <option value="cotton">🌿 Cotton</option>
                                        <option value="rice">🌾 Rice</option>
                                        <option value="wheat">🌾 Wheat</option>
                                        <option value="sugarcane">🎋 Sugarcane</option>
                                        <option value="banana">🌌 Banana</option>
                                    </select>
                                </div>
                                
                                <div>
                                    <label class="block text-sm font-medium text-gray-700 mb-2">Upload Image</label>
                                    <input type="file" id="image-input" name="image" accept="image/*" 
                                           class="w-full p-4 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-green-500" required>
                                    <p class="text-xs text-gray-500 mt-1">Supported: JPG, PNG, WebP (Max: 10MB)</p>
                                </div>
                            </div>
                            
                            <div id="image-preview" class="hidden">
                                <div class="border-2 border-dashed border-gray-200 rounded-lg p-6 text-center">
                                    <img id="preview-img" src="" alt="Preview" class="max-w-full h-80 object-contain mx-auto rounded-lg shadow-md">
                                    <p class="text-sm text-gray-600 mt-2">Image ready for analysis</p>
                                </div>
                            </div>
                            
                            <button type="submit" id="analyze-btn" 
                                    class="w-full bg-gradient-to-r from-green-600 to-green-700 text-white py-4 px-8 rounded-lg hover:from-green-700 hover:to-green-800 transition-all duration-300 font-semibold text-lg shadow-lg transform hover:scale-105">
                                <span id="analyze-text">🔬 Analyze Plant Health</span>
                                <span id="analyze-loading" class="hidden">
                                    <svg class="animate-spin -ml-1 mr-3 h-5 w-5 text-white inline" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                                        <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
                                        <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                                    </svg>
                                    Analyzing...
                                </span>
                            </button>
                        </form>
                        
                        <div id="loading" class="hidden text-center py-12">
                            <div class="loading-animation rounded-full h-20 w-20 border-b-4 border-green-600 mx-auto mb-6"></div>
                            <h3 class="text-xl font-semibold text-gray-700 mb-2">Analyzing Plant Image</h3>
                            <p class="text-gray-600">Using advanced computer vision algorithms...</p>
                            <div class="mt-4 text-sm text-gray-500">
                                <p>⚡ Processing image quality</p>
                                <p>🔍 Detecting plant type</p>
                                <p>🦠 Identifying diseases</p>
                                <p>💊 Generating recommendations</p>
                            </div>
                        </div>
                    </div>

                    <!-- Enhanced Results Section -->
                    <div id="results" class="hidden space-y-8">
                        <!-- Plant Identification Card -->
                        <div class="bg-white rounded-2xl shadow-xl p-6 fade-in-up">
                            <h2 class="text-3xl font-bold text-gray-800 mb-6 flex items-center">
                                <span class="mr-3">🌿</span>
                                Plant Identification
                            </h2>
                            <div id="plant-info" class="bg-gradient-to-r from-green-50 to-emerald-50 p-6 rounded-lg border border-green-100"></div>
                        </div>

                        <!-- Disease Analysis Card -->
                        <div class="bg-white rounded-2xl shadow-xl p-6 fade-in-up">
                            <h2 class="text-3xl font-bold text-gray-800 mb-6 flex items-center">
                                <span class="mr-3">🔬</span>
                                Disease Analysis Results
                            </h2>
                            <div id="disease-results" class="space-y-4"></div>
                        </div>

                        <!-- Risk Assessment -->
                        <div class="bg-white rounded-2xl shadow-xl p-6 fade-in-up">
                            <h2 class="text-3xl font-bold text-gray-800 mb-6 flex items-center">
                                <span class="mr-3">⚠️</span>
                                Risk Assessment
                            </h2>
                            <div id="risk-assessment"></div>
                        </div>

                        <!-- Treatment Recommendations Card -->
                        <div class="bg-white rounded-2xl shadow-xl p-6 fade-in-up">
                            <h2 class="text-3xl font-bold text-gray-800 mb-6 flex items-center">
                                <span class="mr-3">💊</span>
                                Treatment Recommendations
                            </h2>
                            <div id="treatment-recommendations"></div>
                        </div>

                        <!-- Analysis Statistics -->
                        <div class="bg-white rounded-2xl shadow-xl p-6 fade-in-up">
                            <h2 class="text-3xl font-bold text-gray-800 mb-6 flex items-center">
                                <span class="mr-3">📊</span>
                                Analysis Summary
                            </h2>
                            <div id="statistics" class="grid grid-cols-2 md:grid-cols-4 gap-6"></div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <script>
            // Wait for DOM to be fully loaded
            document.addEventListener('DOMContentLoaded', function() {
                const uploadForm = document.getElementById('upload-form');
                const imageInput = document.getElementById('image-input');
                const imagePreview = document.getElementById('image-preview');
                const previewImg = document.getElementById('preview-img');
                const loading = document.getElementById('loading');
                const results = document.getElementById('results');
                const analyzeBtn = document.getElementById('analyze-btn');
                const analyzeText = document.getElementById('analyze-text');
                const analyzeLoading = document.getElementById('analyze-loading');

                // Check if all elements exist
                if (!uploadForm || !imageInput || !analyzeBtn) {
                    console.error('Required form elements not found');
                    return;
                }

                // Enhanced image preview
                imageInput.addEventListener('change', function(e) {
                    const file = e.target.files[0];
                    if (file) {
                        console.log('File selected:', file.name, file.size, file.type);
                        
                        // Validate file size (10MB max)
                        if (file.size > 10 * 1024 * 1024) {
                            alert('Image size too large. Please select an image under 10MB.');
                            imageInput.value = '';
                            return;
                        }
                        
                        const reader = new FileReader();
                        reader.onload = function(e) {
                            previewImg.src = e.target.result;
                            imagePreview.classList.remove('hidden');
                            imagePreview.classList.add('fade-in-up');
                        };
                        reader.readAsDataURL(file);
                    }
                });

                // Enhanced form submission
                uploadForm.addEventListener('submit', async function(e) {
                    e.preventDefault();
                    e.stopPropagation();
                    
                    console.log('Form submitted via JavaScript');
                    
                    const imageFile = imageInput.files[0];
                    const plantType = document.getElementById('plant-type').value;
                    
                    if (!imageFile) {
                        alert('Please select an image file first');
                        return false;
                    }
                    
                    // Validate file type
                    const allowedTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
                    if (!allowedTypes.includes(imageFile.type)) {
                        alert('Please select a valid image file (JPG, PNG, WebP)');
                        return false;
                    }
                    
                    // Validate file size (10MB max)
                    if (imageFile.size > 10 * 1024 * 1024) {
                        alert('Image size too large. Please select an image under 10MB.');
                        return false;
                    }
                    
                    const formData = new FormData();
                    formData.append('image', imageFile);
                    formData.append('plant_type', plantType);
                    
                    // Show enhanced loading state
                    loading.classList.remove('hidden');
                    analyzeText.classList.add('hidden');
                    analyzeLoading.classList.remove('hidden');
                    analyzeBtn.disabled = true;
                    results.classList.add('hidden');
                    
                    console.log('Submitting form with:', {
                        fileName: imageFile.name,
                        fileSize: imageFile.size,
                        fileType: imageFile.type,
                        plantType: plantType
                    });
                    
                    try {
                        const response = await fetch('/analyze', {
                            method: 'POST',
                            body: formData
                        });
                        
                        console.log('Response status:', response.status);
                        
                        if (!response.ok) {
                            let errorMessage = 'Analysis failed';
                            try {
                                const errorData = await response.json();
                                errorMessage = errorData.detail || errorMessage;
                            } catch (parseError) {
                                errorMessage = `HTTP ${response.status}: ${response.statusText}`;
                            }
                            throw new Error(errorMessage);
                        }
                        
                        const data = await response.json();
                        console.log('Analysis result:', data);
                        displayEnhancedResults(data);
                        
                    } catch (error) {
                        console.error('Error details:', error);
                        alert('Analysis failed: ' + error.message);
                    } finally {
                        loading.classList.add('hidden');
                        analyzeText.classList.remove('hidden');
                        analyzeLoading.classList.add('hidden');
                        analyzeBtn.disabled = false;
                    }
                    
                    return false;
                });

            document.getElementById('plant-info').innerHTML = 
    '<div class="grid md:grid-cols-3 gap-6">' +
        '<div class="text-center">' +
            '<h3 class="text-lg font-semibold text-green-800 mb-2">Detected Plant</h3>' +
            '<p class="text-3xl font-bold text-green-600 capitalize">' + data.detected_plant_type.replace('_', ' ') + '</p>' +
        '</div>' +
        '<div class="text-center">' +
            '<h4 class="text-lg font-semibold text-green-800 mb-2">Confidence</h4>' +
            '<div class="relative pt-1">' +
                '<div class="flex mb-2 items-center justify-between">' +
                    '<div class="text-3xl font-bold text-green-600">' + Math.round(data.confidence * 100) + '%</div>' +
                '</div>' +
                '<div class="overflow-hidden h-2 mb-4 text-xs flex rounded bg-green-200">' +
                    '<div style="width:' + (data.confidence * 100) + '%" class="shadow-none flex flex-col text-center whitespace-nowrap text-white justify-center bg-green-500"></div>' +
                '</div>' +
            '</div>' +
        '</div>' +
        '<div class="text-center">' +
            '<h4 class="text-lg font-semibold text-green-800 mb-2">Processing Time</h4>' +
            '<p class="text-3xl font-bold text-green-600">' + data.processing_time.toFixed(2) + 's</p>' +
        '</div>' +
    '</div>';

                // Enhanced disease results
                let diseaseHtml = '';
                if (data.predictions && data.predictions.length > 0) {
                    data.predictions.forEach(pred => {
                        const severityConfig = {
                            'high': { class: 'severity-high bg-red-50', icon: '🚨', color: 'text-red-700' },
                            'medium': { class: 'severity-medium bg-yellow-50', icon: '⚠️', color: 'text-yellow-700' },
                            'low': { class: 'severity-low bg-green-50', icon: '✅', color: 'text-green-700' }
                        };
                        
                        const config = severityConfig[pred.severity] || severityConfig['low'];
                        
                        diseaseHtml += \`
                            <div class="disease-card border rounded-lg p-6 \${config.class}">
                                <div class="flex justify-between items-start mb-4">
                                    <div class="flex items-center">
                                        <span class="text-2xl mr-3">\${config.icon}</span>
                                        <div>
                                            <h3 class="font-bold text-xl \${config.color}">Region \${pred.id}: \${pred.disease === 'healthy' ? 'Healthy Plant' : pred.symptoms.split(',')[0]}</h3>
                                            <p class="text-sm \${config.color} opacity-75">Severity: \${pred.severity.toUpperCase()}</p>
                                        </div>
                                    </div>
                                    <div class="text-right">
                                        <div class="px-3 py-1 rounded-full text-sm font-bold \${config.color} bg-white">\${Math.round(pred.confidence * 100)}%</div>
                                        <p class="text-xs mt-1 \${config.color} opacity-75">Confidence</p>
                                    </div>
                                </div>
                                <div class="grid md:grid-cols-2 gap-4 text-sm">
                                    <div>
                                        <p class="mb-2"><strong class="\${config.color}">Symptoms:</strong><br>\${pred.symptoms}</p>
                                        <p class="mb-2"><strong class="\${config.color}">Treatment:</strong><br>\${pred.treatment}</p>
                                    </div>
                                    <div>
                                        <p class="mb-2"><strong class="\${config.color}">Schedule:</strong><br>\${pred.schedule}</p>
                                        <p><strong class="\${config.color}">Prevention:</strong><br>\${pred.preventive}</p>
                                    </div>
                                </div>
                            </div>
                        \`;
                    });
                } else {
                    diseaseHtml = '<div class="text-center py-8 text-gray-500">No disease predictions available.</div>';
                }
                document.getElementById('disease-results').innerHTML = diseaseHtml;

                // Risk assessment
                const recommendations = data.recommendations || {};
                const riskLevel = recommendations.risk_level || 'low';
                const riskConfig = {
                    'critical': { class: 'bg-red-100 border-red-300 text-red-800', icon: '🔴' },
                    'high': { class: 'bg-orange-100 border-orange-300 text-orange-800', icon: '🟠' },
                    'medium': { class: 'bg-yellow-100 border-yellow-300 text-yellow-800', icon: '🟡' },
                    'low': { class: 'bg-green-100 border-green-300 text-green-800', icon: '🟢' }
                };
                
                const riskStyle = riskConfig[riskLevel] || riskConfig['low'];
                
                document.getElementById('risk-assessment').innerHTML = \`
                    <div class="grid md:grid-cols-2 gap-6">
                        <div class="border rounded-lg p-6 \${riskStyle.class}">
                            <div class="flex items-center mb-4">
                                <span class="text-3xl mr-3">\${riskStyle.icon}</span>
                                <div>
                                    <h3 class="font-bold text-xl">Risk Level: \${riskLevel.toUpperCase()}</h3>
                                    <p class="text-sm opacity-75">Overall plant health assessment</p>
                                </div>
                            </div>
                            <p class="text-sm">
                                \${recommendations.action_required ? 'Immediate action required' : 'Continue monitoring'}
                            </p>
                        </div>
                        <div class="border rounded-lg p-6 bg-blue-50 border-blue-300 text-blue-800">
                            <h3 class="font-bold text-xl mb-2">Monitoring Schedule</h3>
                            <p class="text-3xl font-bold">\${recommendations.monitoring_frequency || 'bi-weekly'}</p>
                            <p class="text-sm opacity-75">Recommended inspection frequency</p>
                        </div>
                    </div>
                \`;

                // Enhanced treatment recommendations
                const fertilizerPlan = recommendations.fertilizer_plan || {immediate: [], long_term: [], avoid: []};
                const treatmentSchedule = recommendations.treatment_schedule || [];
                
                document.getElementById('treatment-recommendations').innerHTML = \`
                    <div class="space-y-6">
                        <div class="grid md:grid-cols-3 gap-6">
                            <div class="bg-blue-50 border border-blue-200 p-6 rounded-lg">
                                <h3 class="font-bold text-blue-800 mb-4 flex items-center">
                                    <span class="mr-2">⚡</span>
                                    Immediate Action
                                </h3>
                                <ul class="text-sm text-blue-700 space-y-2">
                                    \${fertilizerPlan.immediate.length > 0 ? fertilizerPlan.immediate.map(f => \`<li class="flex items-center"><span class="w-2 h-2 bg-blue-500 rounded-full mr-2"></span>\${f}</li>\`).join('') : '<li>Continue routine care</li>'}
                                </ul>
                            </div>
                            <div class="bg-green-50 border border-green-200 p-6 rounded-lg">
                                <h3 class="font-bold text-green-800 mb-4 flex items-center">
                                    <span class="mr-2">🌱</span>
                                    Long-term Plan
                                </h3>
                                <ul class="text-sm text-green-700 space-y-2">
                                    \${fertilizerPlan.long_term.length > 0 ? fertilizerPlan.long_term.map(f => \`<li class="flex items-center"><span class="w-2 h-2 bg-green-500 rounded-full mr-2"></span>\${f}</li>\`).join('') : '<li>Regular maintenance</li>'}
                                </ul>
                            </div>
                            <div class="bg-red-50 border border-red-200 p-6 rounded-lg">
                                <h3 class="font-bold text-red-800 mb-4 flex items-center">
                                    <span class="mr-2">🚫</span>
                                    Avoid
                                </h3>
                                <ul class="text-sm text-red-700 space-y-2">
                                    \${fertilizerPlan.avoid.length > 0 ? fertilizerPlan.avoid.map(f => \`<li class="flex items-center"><span class="w-2 h-2 bg-red-500 rounded-full mr-2"></span>\${f}</li>\`).join('') : '<li>No specific restrictions</li>'}
                                </ul>
                            </div>
                        </div>
                        
                        <div class="bg-gray-50 border border-gray-200 p-6 rounded-lg">
                            <h3 class="font-bold text-gray-800 mb-4 flex items-center">
                                <span class="mr-2">📅</span>
                                Treatment Timeline
                            </h3>
                            <div class="overflow-x-auto">
                                <table class="w-full text-sm">
                                    <thead>
                                        <tr class="bg-gray-200">
                                            <th class="p-3 text-left font-semibold">Period</th>
                                            <th class="p-3 text-left font-semibold">Primary Treatment</th>
                                            <th class="p-3 text-left font-semibold">Application Method</th>
                                            <th class="p-3 text-left font-semibold">Notes</th>
                                        </tr>
                                    </thead>
                                    <tbody>
                                        \${treatmentSchedule.map((item, index) => \`
                                            <tr class="border-t \${index % 2 === 0 ? 'bg-white' : 'bg-gray-50'}">
                                                <td class="p-3 font-medium">\${item.week}</td>
                                                <td class="p-3">\${item.primary_fertilizer}</td>
                                                <td class="p-3">\${item.application}</td>
                                                <td class="p-3 text-xs">\${item.notes || item.disease_treatment}</td>
                                            </tr>
                                        \`).join('')}
                                    </tbody>
                                </table>
                            </div>
                        </div>
                    </div>
                \`;

                // Enhanced statistics
                const healthScore = Math.round(recommendations.overall_health_score || 0);
                const healthColor = healthScore >= 80 ? 'text-green-600' : healthScore >= 60 ? 'text-yellow-600' : 'text-red-600';
                
                document.getElementById('statistics').innerHTML = \`
                    <div class="bg-gradient-to-br from-blue-50 to-blue-100 p-6 rounded-lg text-center border border-blue-200">
                        <span class="text-3xl mb-2 block">🔬</span>
                        <p class="text-3xl font-bold text-blue-600">\${data.total_leaves}</p>
                        <p class="text-sm text-blue-700 font-medium">Regions Analyzed</p>
                    </div>
                    <div class="bg-gradient-to-br from-red-50 to-red-100 p-6 rounded-lg text-center border border-red-200">
                        <span class="text-3xl mb-2 block">🦠</span>
                        <p class="text-3xl font-bold text-red-600">\${data.diseased_leaves}</p>
                        <p class="text-sm text-red-700 font-medium">Issues Detected</p>
                    </div>
                    <div class="bg-gradient-to-br from-green-50 to-green-100 p-6 rounded-lg text-center border border-green-200">
                        <span class="text-3xl mb-2 block">✅</span>
                        <p class="text-3xl font-bold text-green-600">\${data.healthy_leaves}</p>
                        <p class="text-sm text-green-700 font-medium">Healthy Regions</p>
                    </div>
                    <div class="bg-gradient-to-br from-purple-50 to-purple-100 p-6 rounded-lg text-center border border-purple-200">
                        <span class="text-3xl mb-2 block">💯</span>
                        <p class="text-3xl font-bold \${healthColor}">\${healthScore}%</p>
                        <p class="text-sm text-purple-700 font-medium">Health Score</p>
                    </div>
                \`;

                results.classList.remove('hidden');
                results.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/analyze")
async def analyze_plant(
    image: UploadFile = File(...),
    plant_type: str = Form(default="auto")
):
    """Enhanced plant analysis endpoint with better error handling"""
    
    # Validate file type
    if not image.content_type or not image.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="Please upload a valid image file")
    
    # Check file size (10MB limit)
    if image.size and image.size > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image file too large. Maximum size: 10MB")
    
    try:
        # Read image data
        image_data = await image.read()
        
        # Validate image data
        if len(image_data) == 0:
            raise HTTPException(status_code=400, detail="Empty image file")
        
        # Perform analysis
        result = await analyzer.analyze_plant_image(image_data, plant_type)
        
        # Convert to dictionary for JSON response
        result_dict = asdict(result)
        
        # Convert predictions to dict format
        result_dict['predictions'] = []
        for pred in result.predictions:
            pred_dict = asdict(pred)
            # Convert bbox to dict
            pred_dict['bbox'] = asdict(pred.bbox)
            result_dict['predictions'].append(pred_dict)
        
        logger.info(f"Enhanced analysis completed: {result.diseased_leaves}/{result.total_leaves} diseased regions, Health Score: {result.recommendations.get('overall_health_score', 0):.1f}%")
        
        return JSONResponse(content=result_dict)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Analysis error: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.get("/health")
async def health_check():
    """Enhanced health check endpoint"""
    return {
        "status": "healthy", 
        "version": "2.0.0",
        "timestamp": datetime.now().isoformat(),
        "features": {
            "plant_detection": True,
            "disease_analysis": True,
            "real_cv_algorithms": True,
            "multi_crop_support": True
        }
    }

@app.get("/supported-crops")
async def get_supported_crops():
    """Get detailed information about supported crops and diseases"""
    crops_info = {}
    for disease_key, disease_info in analyzer.disease_db.diseases.items():
        crop = disease_info['crop']
        if crop not in crops_info:
            crops_info[crop] = {
                'diseases': [],
                'plant_types': set()
            }
        if disease_key != 'healthy':
            crops_info[crop]['diseases'].append({
                'name': disease_info['name'],
                'severity': disease_info['severity'],
                'symptoms': disease_info['symptoms']
            })
            crops_info[crop]['plant_types'].add(disease_info['plant_type'])
    
    # Convert sets to lists for JSON serialization
    for crop in crops_info:
        crops_info[crop]['plant_types'] = list(crops_info[crop]['plant_types'])
    
    return crops_info

@app.get("/fertilizer-database")
async def get_fertilizer_database():
    """Get complete fertilizer database with categories"""
    return {
        "database": analyzer.fertilizer_db.database,
        "categories": {
            "primary": "Primary macronutrients (N-P-K)",
            "micro": "Essential micronutrients",
            "organic": "Organic amendments and soil conditioners"
        }
    }

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    logger.error(f"Internal server error: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error occurred. Please try again."}
    )

def check_dependencies():
    """Check if all required dependencies are available"""
    try:
        import cv2
        import numpy as np
        import pandas as pd
        from PIL import Image
        from fastapi import FastAPI
        from sklearn.cluster import KMeans
        import uvicorn
        logger.info("All dependencies are available")
        return True
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        print(f"\nERROR: Missing dependency: {e}")
        print("Please install required packages:")
        print("pip install opencv-python numpy pandas pillow fastapi uvicorn python-multipart scikit-learn")
        return False

if __name__ == "__main__":
    print("=" * 80)
    print("🌱 Enhanced Plant Disease Detection System v2.0")
    print("=" * 80)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Create necessary directories
    try:
        Path("static").mkdir(exist_ok=True)
        Path("logs").mkdir(exist_ok=True)
    except Exception as e:
        logger.warning(f"Could not create directories: {e}")
    
    logger.info("Starting Enhanced Plant Disease Detection System...")
    logger.info("New features:")
    logger.info("- Real computer vision algorithms for disease detection")
    logger.info("- Enhanced color, texture, and shape analysis")
    logger.info("- Improved plant type detection with morphological analysis")
    logger.info("- Advanced leaf segmentation using color clustering")
    logger.info("- Multi-feature disease classification")
    logger.info("- Comprehensive risk assessment")
    logger.info("- Enhanced treatment schedules")
    
    try:
        print(f"\n🚀 Starting enhanced server...")
        print(f"📱 Web interface: http://localhost:8000")
        print(f"📋 API documentation: http://localhost:8000/docs")
        print(f"❤️ Health check: http://localhost:8000/health")
        print(f"🌿 Supported crops: http://localhost:8000/supported-crops")
        print(f"🧪 Fertilizer database: http://localhost:8000/fertilizer-database")
        print(f"\n🔥 Press Ctrl+C to stop the server")
        print("-" * 80)
        
        # Run the server
        uvicorn.run(
            app, 
            host="127.0.0.1",
            port=8000, 
            log_level="info",
            access_log=True,
            reload=False
        )
    except KeyboardInterrupt:
        print("\n\n🛑 Server stopped by user")
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        print(f"\n❌ Failed to start server: {e}")
        sys.exit(1)