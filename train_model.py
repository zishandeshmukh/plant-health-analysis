import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os
import json
from tqdm import tqdm
import time
import sys
from pathlib import Path

# --- Configuration ---
# !!! IMPORTANT: CHANGE THIS PATH !!!
# Download PlantVillage dataset (https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
# Unzip it, and point this to the 'plantvillage dataset' folder (the one with 'color', 'grayscale', 'segmented')
# We will use the 'color' folder.
DATA_DIR = 'D:/final projects/plant disease/plantvillage dataset/color'

MODEL_SAVE_PATH = 'plant_disease_model.pt'
CLASSES_SAVE_PATH = 'plant_disease_classes.json'
NUM_EPOCHS = 15  # EfficientNet trains fast
BATCH_SIZE = 64
LEARNING_RATE = 0.001
# ---------------------

def train_model():
    """
    Trains an EfficientNet-B0 model on the PlantVillage dataset
    and saves the model weights and class names.
    """
    print(f"Starting training process...")
    
    # 1. Define data transformations
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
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
        print("Please download the PlantVillage dataset (color) and update the DATA_DIR variable.")
        sys.exit(1)

    # We'll split the dataset 80/20 for train/val
    full_dataset = datasets.ImageFolder(DATA_DIR, data_transforms['train'])
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    # Set transforms for each split
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    train_dataset.dataset.transform = data_transforms['train']
    val_dataset.dataset.transform = data_transforms['val']
    
    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True),
        'val': DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    }
    
    dataset_sizes = {'train': len(train_dataset), 'val': len(val_dataset)}
    class_names = full_dataset.classes
    num_classes = len(class_names)
    
    # Save the class names
    print(f"Found {num_classes} classes. Saving to {CLASSES_SAVE_PATH}")
    with open(CLASSES_SAVE_PATH, 'w') as f:
        json.dump(class_names, f, indent=2)

    # 3. Load the pre-trained EfficientNet model
    print("Loading pre-trained EfficientNet-B0...")
    model = models.efficientnet_b0(pretrained=True)
    
    # Freeze all parameters except the final classifier
    for param in model.parameters():
        param.requires_grad = False
        
    # Replace the final classifier layer (which is now the only trainable part)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    
    # 4. Set up training
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Training on device: {device}")

    criterion = nn.CrossEntropyLoss()
    # Only optimize the parameters of the final layer
    optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE)
    
    # 5. Run the training loop
    best_model_wts = model.state_dict()
    best_acc = 0.0
    
    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        epoch_start = time.time()
        
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            
            # Use tqdm for a nice progress bar
            for inputs, labels in tqdm(dataloaders[phase], desc=f"{phase.capitalize()}"):
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            
            print(f"{phase.capitalize()} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            # Deep copy the model
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = model.state_dict()
                
        print(f"Epoch completed in {(time.time() - epoch_start):.2f}s")

    # 6. Save the best model
    print(f"\nTraining complete. Best Val Acc: {best_acc:.4f}")
    print(f"Saving best model to {MODEL_SAVE_PATH}")
    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print("Done!")

if __name__ == '__main__':
    # Create necessary folders
    Path('utils').mkdir(exist_ok=True)
    Path('static').mkdir(exist_ok=True)
    
    train_model()