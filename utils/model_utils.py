import torch
import torch.nn as nn
import torchvision.models as models
from ultralytics import YOLO
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional, Any
import json

logger = logging.getLogger(__name__)

class EfficientNetClassifier(nn.Module):
    """
    Custom EfficientNet-based classifier for plant disease detection
    """
    
    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        super(EfficientNetClassifier, self).__init__()
        
        # Use EfficientNet-B0 as backbone (lightweight but effective)
        self.backbone = models.efficientnet_b0(pretrained=pretrained)
        
        # Modify classifier head
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes)
        )
        
        self.num_classes = num_classes
    
    def forward(self, x):
        return self.backbone(x)
    
    def get_features(self, x):
        """Extract features before classification"""
        features = self.backbone.features(x)
        features = self.backbone.avgpool(features)
        features = torch.flatten(features, 1)
        return features


class ResNetClassifier(nn.Module):
    """
    ResNet-based classifier as alternative to EfficientNet
    """
    
    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        super(ResNetClassifier, self).__init__()
        
        # Use ResNet-34 for balance between accuracy and speed
        self.backbone = models.resnet34(pretrained=pretrained)
        
        # Modify final layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes)
        )
        
        self.num_classes = num_classes
    
    def forward(self, x):
        return self.backbone(x)


class ModelManager:
    """
    Manages loading and inference for both YOLO and CNN models
    """
    
    def __init__(self, device: torch.device, model_config: Dict[str, Any]):
        self.device = device
        self.config = model_config
        
        # Model paths
        self.yolo_path = model_config.get('yolo_path', 'models/plant_yolo.pt')
        self.cnn_path = model_config.get('cnn_path', 'models/disease_classifier.pt')
        
        # Class mappings
        self.plant_classes = model_config.get('plant_classes', [
            'Tomato', 'Rice', 'Cotton', 'Banana', 'Wheat', 'Maize', 'Other'
        ])
        self.disease_classes = model_config.get('disease_classes', [
            'Healthy', 'Bacterial_Blight', 'Brown_Spot', 'Late_Blight',
            'Leaf_Mold', 'Powdery_Mildew', 'Septoria_Leaf_Spot',
            'Target_Spot', 'Mosaic_Virus', 'Yellow_Leaf_Curl'
        ])
        
        # Models
        self.yolo_model = None
        self.cnn_model = None
        
        # Performance tracking
        self.inference_times = []
    
    def load_yolo_model(self) -> bool:
        """Load YOLOv8 model for object detection"""
        try:
            logger.info("Loading YOLO model...")
            
            # Check if custom model exists, otherwise use pretrained
            if Path(self.yolo_path).exists():
                self.yolo_model = YOLO(self.yolo_path)
                logger.info(f"Loaded custom YOLO model from {self.yolo_path}")
            else:
                # Use pretrained YOLOv8 nano for speed
                self.yolo_model = YOLO('yolov8n.pt')
                logger.info("Loaded pretrained YOLOv8n model")
            
            # Move to device if CUDA available
            if self.device.type == 'cuda':
                self.yolo_model.to(self.device)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            return False
    
    def load_cnn_model(self) -> bool:
        """Load CNN model for disease classification"""
        try:
            logger.info("Loading CNN classification model...")
            
            # Initialize model architecture
            model_type = self.config.get('cnn_type', 'efficientnet')
            
            if model_type == 'efficientnet':
                self.cnn_model = EfficientNetClassifier(
                    num_classes=len(self.disease_classes),
                    pretrained=True
                )
            elif model_type == 'resnet':
                self.cnn_model = ResNetClassifier(
                    num_classes=len(self.disease_classes),
                    pretrained=True
                )
            else:
                raise ValueError(f"Unsupported model type: {model_type}")
            
            # Load custom weights if available
            if Path(self.cnn_path).exists():
                checkpoint = torch.load(self.cnn_path, map_location=self.device)
                self.cnn_model.load_state_dict(checkpoint['model_state_dict'])
                logger.info(f"Loaded custom CNN weights from {self.cnn_path}")
            else:
                logger.info("Using pretrained CNN model (no custom weights found)")
            
            # Move to device and set to eval mode
            self.cnn_model.to(self.device)
            self.cnn_model.eval()
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load CNN model: {e}")
            return False
    
    def detect_plants_and_leaves(self, image: np.ndarray, 
                                confidence_threshold: float = 0.3) -> List[Dict[str, Any]]:
        """
        Use YOLO to detect plants and leaves in the image
        
        Args:
            image: Input image as numpy array
            confidence_threshold: Minimum confidence for detections
            
        Returns:
            List of detection dictionaries
        """
        try:
            # Run YOLO inference
            results = self.yolo_model(image, conf=confidence_threshold, verbose=False)
            
            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        cls = int(box.cls[0].cpu().numpy())
                        
                        # Map YOLO class to plant type
                        plant_type = self._map_yolo_class_to_plant(cls)
                        
                        detection = {
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': float(conf),
                            'plant_type': plant_type,
                            'class_id': cls,
                            'area': int((x2 - x1) * (y2 - y1))
                        }
                        
                        detections.append(detection)
            
            # Sort by confidence (highest first)
            detections.sort(key=lambda x: x['confidence'], reverse=True)
            
            logger.info(f"YOLO detected {len(detections)} objects")
            return detections
            
        except Exception as e:
            logger.error(f"Error in YOLO detection: {e}")
            return []
    
    def classify_disease(self, image_tensor: torch.Tensor) -> Tuple[str, float, np.ndarray]:
        """
        Classify disease using CNN model
        
        Args:
            image_tensor: Preprocessed image tensor
            
        Returns:
            Tuple of (predicted_class, confidence, probabilities)
        """
        try:
            with torch.no_grad():
                # Forward pass
                outputs = self.cnn_model(image_tensor)
                
                # Get probabilities
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                prob_numpy = probabilities.cpu().numpy()[0]
                
                # Get prediction
                confidence, predicted = torch.max(probabilities, 1)
                predicted_class = self.disease_classes[predicted.item()]
                confidence_score = confidence.item()
                
                return predicted_class, confidence_score, prob_numpy
                
        except Exception as e:
            logger.error(f"Error in disease classification: {e}")
            return "Unknown", 0.0, np.zeros(len(self.disease_classes))
    
    def _map_yolo_class_to_plant(self, yolo_class: int) -> str:
        """
        Map YOLO class ID to plant type
        In a production system, this would use a custom-trained YOLO model
        """
        # COCO class mapping (simplified for demo)
        coco_to_plant = {
            # Using some COCO classes as proxies
            0: 'Other',     # person -> Other
            1: 'Other',     # bicycle -> Other
            2: 'Other',     # car -> Other
            56: 'Banana',   # banana (actual COCO class)
            # Add more mappings as needed
        }
        
        return coco_to_plant.get(yolo_class, 'Other')
    
    def ensemble_predict(self, image_tensor: torch.Tensor, 
                        num_crops: int = 5) -> Tuple[str, float]:
        """
        Use ensemble prediction with multiple crops for better accuracy
        
        Args:
            image_tensor: Input image tensor
            num_crops: Number of random crops to use
            
        Returns:
            Tuple of (predicted_class, confidence)
        """
        all_predictions = []
        all_confidences = []
        
        # Original prediction
        pred_class, conf, _ = self.classify_disease(image_tensor)
        all_predictions.append(pred_class)
        all_confidences.append(conf)
        
        # Random crops (data augmentation during inference)
        for _ in range(num_crops - 1):
            # Apply random transformations
            transformed = self._apply_test_time_augmentation(image_tensor)
            pred_class, conf, _ = self.classify_disease(transformed)
            all_predictions.append(pred_class)
            all_confidences.append(conf)
        
        # Majority voting
        from collections import Counter
        pred_counts = Counter(all_predictions)
        final_prediction = pred_counts.most_common(1)[0][0]
        
        # Average confidence for the final prediction
        final_confidence = np.mean([conf for pred, conf in zip(all_predictions, all_confidences) 
                                   if pred == final_prediction])
        
        return final_prediction, final_confidence
    
    def _apply_test_time_augmentation(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Apply random augmentations during inference"""
        # Random horizontal flip
        if np.random.random() > 0.5:
            image_tensor = torch.flip(image_tensor, dims=[3])
        
        # Random rotation (small angle)
        angle = np.random.uniform(-5, 5)
        if abs(angle) > 0.1:
            # Simple rotation approximation using affine transform
            pass  # Simplified for now
        
        return image_tensor
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about loaded models"""
        info = {
            'yolo_loaded': self.yolo_model is not None,
            'cnn_loaded': self.cnn_model is not None,
            'device': str(self.device),
            'plant_classes': len(self.plant_classes),
            'disease_classes': len(self.disease_classes),
            'avg_inference_time': np.mean(self.inference_times) if self.inference_times else 0
        }
        
        if self.cnn_model:
            total_params = sum(p.numel() for p in self.cnn_model.parameters())
            trainable_params = sum(p.numel() for p in self.cnn_model.parameters() if p.requires_grad)
            info.update({
                'cnn_total_params': total_params,
                'cnn_trainable_params': trainable_params
            })
        
        return info
    
    def benchmark_models(self, test_image: np.ndarray, num_runs: int = 10) -> Dict[str, float]:
        """
        Benchmark model inference speed
        
        Args:
            test_image: Test image for benchmarking
            num_runs: Number of inference runs
            
        Returns:
            Dictionary with timing statistics
        """
        import time
        
        yolo_times = []
        cnn_times = []
        
        # Prepare test tensor for CNN
        from utils.preprocessing import ImagePreprocessor
        preprocessor = ImagePreprocessor()
        test_tensor = preprocessor.prepare_for_model(test_image).to(self.device)
        
        # Warm up GPU
        if self.device.type == 'cuda':
            for _ in range(3):
                _ = self.detect_plants_and_leaves(test_image)
                _ = self.classify_disease(test_tensor)
            torch.cuda.synchronize()
        
        # Benchmark YOLO
        for _ in range(num_runs):
            start_time = time.time()
            _ = self.detect_plants_and_leaves(test_image)
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            yolo_times.append(time.time() - start_time)
        
        # Benchmark CNN
        for _ in range(num_runs):
            start_time = time.time()
            _ = self.classify_disease(test_tensor)
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            cnn_times.append(time.time() - start_time)
        
        return {
            'yolo_avg_time': np.mean(yolo_times),
            'yolo_std_time': np.std(yolo_times),
            'cnn_avg_time': np.mean(cnn_times),
            'cnn_std_time': np.std(cnn_times),
            'total_avg_time': np.mean(yolo_times) + np.mean(cnn_times)
        }


class ModelTrainer:
    """
    Utility class for training custom models (for future use)
    """
    
    def __init__(self, device: torch.device):
        self.device = device
    
    def train_cnn_classifier(self, train_loader, val_loader, num_classes: int, 
                           num_epochs: int = 50, learning_rate: float = 0.001):
        """
        Train CNN classifier for disease detection
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_classes: Number of disease classes
            num_epochs: Number of training epochs
            learning_rate: Learning rate for optimizer
        """
        # Initialize model
        model = EfficientNetClassifier(num_classes=num_classes, pretrained=True)
        model.to(self.device)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        
        best_val_acc = 0.0
        train_history = {'loss': [], 'acc': [], 'val_loss': [], 'val_acc': []}
        
        for epoch in range(num_epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = output.max(1)
                train_total += target.size(0)
                train_correct += predicted.eq(target).sum().item()
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for data, target in val_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    output = model(data)
                    loss = criterion(output, target)
                    
                    val_loss += loss.item()
                    _, predicted = output.max(1)
                    val_total += target.size(0)
                    val_correct += predicted.eq(target).sum().item()
            
            # Calculate metrics
            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total
            
            # Update history
            train_history['loss'].append(train_loss / len(train_loader))
            train_history['acc'].append(train_acc)
            train_history['val_loss'].append(val_loss / len(val_loader))
            train_history['val_acc'].append(val_acc)
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_acc': best_val_acc,
                    'train_history': train_history
                }, 'models/best_disease_classifier.pt')
            
            # Update learning rate
            scheduler.step()
            
            logger.info(f'Epoch {epoch+1}/{num_epochs}: '
                       f'Train Loss: {train_loss/len(train_loader):.4f}, '
                       f'Train Acc: {train_acc:.2f}%, '
                       f'Val Loss: {val_loss/len(val_loader):.4f}, '
                       f'Val Acc: {val_acc:.2f}%')
        
        return model, train_history