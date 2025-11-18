import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
from typing import Tuple, List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class ImagePreprocessor:
    """Utility class for image preprocessing operations"""
    
    def __init__(self, target_size: int = 640):
        self.target_size = target_size
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def resize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image while maintaining aspect ratio
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Resized image
        """
        height, width = image.shape[:2]
        
        # Calculate new dimensions
        if max(height, width) > self.target_size:
            scale = self.target_size / max(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            
            # Ensure dimensions are even (required by some models)
            new_width = new_width - (new_width % 2)
            new_height = new_height - (new_height % 2)
            
            image = cv2.resize(image, (new_width, new_height), 
                             interpolation=cv2.INTER_AREA)
        
        return image
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image to [0, 1] range
        
        Args:
            image: Input image
            
        Returns:
            Normalized image
        """
        return image.astype(np.float32) / 255.0
    
    def enhance_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply image enhancement techniques
        
        Args:
            image: Input image
            
        Returns:
            Enhanced image
        """
        # Convert to LAB color space for better enhancement
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        
        # Convert back to BGR
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
    def remove_background(self, image: np.ndarray) -> np.ndarray:
        """
        Simple background removal using GrabCut algorithm
        
        Args:
            image: Input image
            
        Returns:
            Image with background removed
        """
        try:
            height, width = image.shape[:2]
            
            # Create initial mask
            mask = np.zeros((height, width), np.uint8)
            
            # Define rectangle for foreground (center 80% of image)
            rect = (int(width * 0.1), int(height * 0.1), 
                   int(width * 0.8), int(height * 0.8))
            
            # Initialize GrabCut
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            
            # Apply GrabCut
            cv2.grabCut(image, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
            
            # Create final mask
            mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
            
            # Apply mask
            result = image * mask2[:, :, np.newaxis]
            
            return result
            
        except Exception as e:
            logger.warning(f"Background removal failed: {e}")
            return image
    
    def crop_region(self, image: np.ndarray, bbox: List[int]) -> np.ndarray:
        """
        Crop region from image with padding
        
        Args:
            image: Input image
            bbox: Bounding box [x1, y1, x2, y2]
            
        Returns:
            Cropped image region
        """
        x1, y1, x2, y2 = bbox
        height, width = image.shape[:2]
        
        # Add padding (10% of bbox size)
        padding_x = int((x2 - x1) * 0.1)
        padding_y = int((y2 - y1) * 0.1)
        
        # Apply padding with bounds checking
        x1 = max(0, x1 - padding_x)
        y1 = max(0, y1 - padding_y)
        x2 = min(width, x2 + padding_x)
        y2 = min(height, y2 + padding_y)
        
        return image[y1:y2, x1:x2]
    
    def augment_image(self, image: np.ndarray) -> List[np.ndarray]:
        """
        Apply data augmentation for better detection
        
        Args:
            image: Input image
            
        Returns:
            List of augmented images
        """
        augmented = [image]  # Original image
        
        # Rotation
        center = (image.shape[1] // 2, image.shape[0] // 2)
        for angle in [-5, 5]:
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]))
            augmented.append(rotated)
        
        # Brightness adjustment
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        for brightness_factor in [0.8, 1.2]:
            hsv_adjusted = hsv.copy()
            hsv_adjusted[:, :, 2] = np.clip(hsv_adjusted[:, :, 2] * brightness_factor, 0, 255)
            bright_adjusted = cv2.cvtColor(hsv_adjusted, cv2.COLOR_HSV2BGR)
            augmented.append(bright_adjusted)
        
        return augmented
    
    def prepare_for_model(self, image: np.ndarray) -> torch.Tensor:
        """
        Prepare image tensor for model inference
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Preprocessed tensor
        """
        # Convert to PIL
        if len(image.shape) == 3:
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_image = Image.fromarray(image)
        
        # Apply transforms
        tensor = self.transform(pil_image)
        
        return tensor.unsqueeze(0)  # Add batch dimension


class PostProcessor:
    """Utility class for post-processing detection results"""
    
    def __init__(self, confidence_threshold: float = 0.3, nms_threshold: float = 0.5):
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
    
    def non_max_suppression(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Apply Non-Maximum Suppression to remove duplicate detections
        
        Args:
            detections: List of detection dictionaries
            
        Returns:
            Filtered detections
        """
        if not detections:
            return []
        
        # Extract bounding boxes and scores
        boxes = []
        scores = []
        indices = []
        
        for i, det in enumerate(detections):
            if det['confidence'] >= self.confidence_threshold:
                boxes.append(det['bbox'])
                scores.append(det['confidence'])
                indices.append(i)
        
        if not boxes:
            return []
        
        # Convert to numpy arrays
        boxes = np.array(boxes)
        scores = np.array(scores)
        
        # Apply OpenCV NMS
        nms_indices = cv2.dnn.NMSBoxes(
            boxes.tolist(), 
            scores.tolist(), 
            self.confidence_threshold, 
            self.nms_threshold
        )
        
        # Filter detections
        filtered_detections = []
        if len(nms_indices) > 0:
            for i in nms_indices.flatten():
                original_index = indices[i]
                filtered_detections.append(detections[original_index])
        
        return filtered_detections
    
    def merge_overlapping_regions(self, detections: List[Dict[str, Any]], 
                                 overlap_threshold: float = 0.7) -> List[Dict[str, Any]]:
        """
        Merge overlapping detection regions
        
        Args:
            detections: List of detection dictionaries
            overlap_threshold: IoU threshold for merging
            
        Returns:
            Merged detections
        """
        if len(detections) <= 1:
            return detections
        
        merged = []
        used = set()
        
        for i, det1 in enumerate(detections):
            if i in used:
                continue
                
            # Find overlapping detections
            overlapping = [det1]
            used.add(i)
            
            for j, det2 in enumerate(detections[i+1:], i+1):
                if j in used:
                    continue
                    
                iou = self.calculate_iou(det1['bbox'], det2['bbox'])
                if iou > overlap_threshold:
                    overlapping.append(det2)
                    used.add(j)
            
            # Merge overlapping detections
            if len(overlapping) > 1:
                merged_detection = self.merge_detections(overlapping)
                merged.append(merged_detection)
            else:
                merged.append(det1)
        
        return merged
    
    def calculate_iou(self, box1: List[int], box2: List[int]) -> float:
        """
        Calculate Intersection over Union (IoU) of two bounding boxes
        
        Args:
            box1: First bounding box [x1, y1, x2, y2]
            box2: Second bounding box [x1, y1, x2, y2]
            
        Returns:
            IoU value
        """
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calculate intersection area
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union area
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def merge_detections(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Merge multiple detections into one
        
        Args:
            detections: List of detections to merge
            
        Returns:
            Merged detection
        """
        # Calculate average bounding box
        boxes = [det['bbox'] for det in detections]
        x1_avg = sum(box[0] for box in boxes) // len(boxes)
        y1_avg = sum(box[1] for box in boxes) // len(boxes)
        x2_avg = sum(box[2] for box in boxes) // len(boxes)
        y2_avg = sum(box[3] for box in boxes) // len(boxes)
        
        # Use highest confidence
        max_conf_det = max(detections, key=lambda x: x['confidence'])
        
        merged = {
            'bbox': [x1_avg, y1_avg, x2_avg, y2_avg],
            'confidence': max_conf_det['confidence'],
            'plant_type': max_conf_det['plant_type'],
            'class_id': max_conf_det['class_id']
        }
        
        return merged
    
    def filter_small_detections(self, detections: List[Dict[str, Any]], 
                               min_area: int = 1000) -> List[Dict[str, Any]]:
        """
        Filter out detections that are too small
        
        Args:
            detections: List of detections
            min_area: Minimum area threshold
            
        Returns:
            Filtered detections
        """
        filtered = []
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            area = (x2 - x1) * (y2 - y1)
            
            if area >= min_area:
                filtered.append(det)
        
        return filtered