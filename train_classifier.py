import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os
import json
from tqdm import tqdm

# --- Configuration ---
DATA_DIR = 'path/to/your/PlantVillage'  # <-- CHANGE THIS to your dataset path
MODEL_SAVE_PATH = 'plant_disease_model.pt'
CLASSES_SAVE_PATH = 'plant_disease_classes.json'
NUM_EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
# ---------------------

def train_model():
    print(f"Starting training process...")
    
    # 1. Define data transformations
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # 2. Load the dataset
    print(f"Loading dataset from: {DATA_DIR}")
    if not os.path.exists(DATA_DIR):
        print(f"Error: Dataset directory not found at {DATA_DIR}")
        print("Please download the PlantVillage dataset and update the DATA_DIR variable.")
        return

    image_datasets = {
        'train': datasets.ImageFolder(os.path.join(DATA_DIR, 'train'), data_transforms['train']),
        'val': datasets.ImageFolder(os.path.join(DATA_DIR, 'val'), data_transforms['val'])
    }
    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=BATCH_SIZE, shuffle=True, num_workers=4),
        'val': DataLoader(image_datasets['val'], batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    }

    class_names = image_datasets['train'].classes
    num_classes = len(class_names)
    
    # Save the class names
    print(f"Found {num_classes} classes. Saving to {CLASSES_SAVE_PATH}")
    with open(CLASSES_SAVE_PATH, 'w') as f:
        json.dump(class_names, f)

    # 3. Load the pre-trained EfficientNet model
    print("Loading pre-trained EfficientNet-B0...")
    model = models.efficientnet_b0(pretrained=True)
    
    # Replace the final classifier layer
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    
    # 4. Set up training
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Training on device: {device}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 5. Run the training loop
    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        
        # Training phase
        model.train()
        running_loss = 0.0
        running_corrects = 0
        
        for inputs, labels in tqdm(dataloaders['train'], desc="Training"):
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            
            with torch.set_grad_enabled(True):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        train_loss = running_loss / len(image_datasets['train'])
        train_acc = running_corrects.double() / len(image_datasets['train'])
        print(f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}")

        # Validation phase
        model.eval()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in tqdm(dataloaders['val'], desc="Validation"):
            inputs = inputs.to(device)
            labels = labels.to(device)

            with torch.set_grad_enabled(False):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        val_loss = running_loss / len(image_datasets['val'])
        val_acc = running_corrects.double() / len(image_datasets['val'])
        print(f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    # 6. Save the trained model
    print(f"\nTraining complete. Saving model to {MODEL_SAVE_PATH}")
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print("Done!")

if __name__ == '__main__':
    train_model()