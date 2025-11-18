# ... (near your other imports)
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json

# --- ADD THIS NEW CLASS ---

class AI_DiseaseClassifier:
    """
    A wrapper for the trained EfficientNet model to replace
    the heuristic-based classifier.
    """
    def __init__(self, model_path: str, class_names_path: str):
        try:
            # 1. Load class names
            with open(class_names_path, 'r') as f:
                self.class_names = json.load(f)
            self.num_classes = len(self.class_names)
            
            # 2. Define the model architecture (must match training)
            self.model = models.efficientnet_b0(pretrained=False) # Not loading pretrained weights here
            num_ftrs = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Linear(num_ftrs, self.num_classes)

            # 3. Load the trained weights
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model = self.model.to(self.device)
            self.model.eval() # Set to evaluation mode
            
            # 4. Define the image transformation
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            
            logger.info(f"AI Classifier loaded successfully from {model_path} on {self.device}")

        except Exception as e:
            logger.critical(f"Failed to load AI classifier model: {e}")
            raise e

    def classify_disease(self, leaf_roi: np.ndarray) -> Dict[str, any]:
        """
        Classifies a single leaf Region of Interest (ROI)
        
        Args:
            leaf_roi (np.ndarray): The cropped image of a leaf (in RGB format)
            
        Returns:
            Dict: {'disease': 'disease_name', 'confidence': 0.99}
        """
        try:
            # Convert NumPy array (RGB) to PIL Image
            image = Image.fromarray(leaf_roi)
            
            # Apply transformations
            input_tensor = self.transform(image)
            input_batch = input_tensor.unsqueeze(0) # Create a mini-batch as expected by the model
            
            input_batch = input_batch.to(self.device)

            with torch.no_grad():
                output = self.model(input_batch)
                # Apply softmax to get probabilities
                probabilities = torch.nn.functional.softmax(output[0], dim=0)
            
            # Get the top prediction
            confidence, index = torch.max(probabilities, 0)
            disease_name = self.class_names[index.item()]
            
            # Convert from PlantVillage format (e.g., "Tomato___Bacterial_spot")
            # to your database format (e.g., "cotton_bacterial_blight")
            # This is a simple conversion, you may need to make it more robust.
            
            # Simplified mapping:
            # We need to map 'Tomato___Bacterial_spot' to a key your DB understands.
            # For now, let's just return the raw name. You will need to
            # update your DiseaseDatabase to use the PlantVillage names.
            
            # **IMPORTANT**: For this to work, you MUST update your `DiseaseDatabase` keys
            # to match the names in `plant_disease_classes.json`
            # (e.g., change 'cotton_bacterial_blight' to 'Cotton___Bacterial_blight')
            
            # Or, create a mapping dictionary here. Let's do a simple mapping.
            db_key = self.map_pv_to_db(disease_name)

            return {
                'disease': db_key,
                'confidence': float(confidence.item())
            }
            
        except Exception as e:
            logger.error(f"Error during AI classification: {e}")
            return {'disease': 'healthy', 'confidence': 0.5} # Fallback

    def map_pv_to_db(self, pv_name: str) -> str:
        """
        Maps PlantVillage names (e.g., "Cotton___Bacterial_blight")
        to your database keys (e.g., "cotton_bacterial_blight").
        This is a placeholder - you should make this robust.
        """
        if pv_name == "Cotton___Bacterial_blight":
            return "cotton_bacterial_blight"
        if pv_name == "Rice___Blast":
            return "rice_blast"
        if pv_name == "Rice___Brown_Spot":
            return "rice_brown_spot"
        if pv_name == "Wheat___Leaf_rust":
            return "wheat_leaf_rust"
        if pv_name == "Wheat___Powdery_mildew":
            return "wheat_powdery_mildew"
        
        # Fallback for healthy
        if "healthy" in pv_name.lower():
            return "healthy"
            
        # Default fallback
        logger.warning(f"No direct mapping for '{pv_name}'. Defaulting to 'healthy'.")
        return "healthy"

# --- END OF NEW CLASS ---