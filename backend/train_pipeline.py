"""
Crop Disease Detection - Training Pipeline
PyTorch implementation with Transfer Learning

Models: ResNet50, EfficientNet-B0, MobileNetV2, InceptionV3
Dataset: PlantVillage or custom agricultural datasets
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from sklearn.model_selection import train_test_split
import os
import json
from tqdm import tqdm
import pandas as pd
from collections import defaultdict
import time

# Configuration
class Config:
    # Paths
    DATA_DIR = 'C:\\Users\\Shaon Paul\\Documents\\VS_Code\\Crop Disease Detection\\data\\plantvillage'
    MODEL_DIR = './models'
    RESULTS_DIR = './results'
    
    # Training parameters
    IMG_SIZE = 224
    BATCH_SIZE = 32
    NUM_EPOCHS = 50
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    
    # Model selection
    MODELS = ['resnet50', 'efficientnet_b0', 'mobilenet_v2', 'inception_v3']
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Data split
    TRAIN_SPLIT = 0.7
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15
    
    # Class names (example - adjust based on your dataset)
    CLASS_NAMES = [
        'Tomato_Late_blight', 'Tomato_Early_blight', 'Tomato_Bacterial_spot',
        'Tomato_Leaf_Mold', 'Potato_Late_blight', 'Potato_Early_blight',
        'Pepper_Bacterial_spot', 'Corn_Common_rust', 'Healthy'
    ]


# Custom Dataset Class
class CropDiseaseDataset(Dataset):
    """Custom dataset for crop disease images"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


# Data Augmentation and Preprocessing
def get_transforms(split='train'):
    """Get transforms for train/val/test splits"""
    
    if split == 'train':
        return transforms.Compose([
            transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=30),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])


# Model Architecture Factory
class ModelFactory:
    """Factory class to create different pretrained models"""
    
    @staticmethod
    def create_model(model_name, num_classes, pretrained=True):
        """Create and return the specified model"""
        
        if model_name == 'resnet50':
            model = models.resnet50(pretrained=pretrained)
            num_ftrs = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_ftrs, num_classes)
            )
        
        elif model_name == 'efficientnet_b0':
            model = models.efficientnet_b0(pretrained=pretrained)
            num_ftrs = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(num_ftrs, num_classes)
            )
        
        elif model_name == 'mobilenet_v2':
            model = models.mobilenet_v2(pretrained=pretrained)
            num_ftrs = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(num_ftrs, num_classes)
            )
        
        elif model_name == 'inception_v3':
            model = models.inception_v3(pretrained=pretrained, aux_logits=True)
            num_ftrs = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_ftrs, num_classes)
            )
            # Handle auxiliary classifier
            num_aux_ftrs = model.AuxLogits.fc.in_features
            model.AuxLogits.fc = nn.Linear(num_aux_ftrs, num_classes)
        
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        return model


# Training Class
class Trainer:
    """Trainer class for model training and evaluation"""
    
    def __init__(self, model, train_loader, val_loader, config):
        self.model = model.to(config.DEVICE)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # Loss function with class weights for imbalance
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
        
        # Tracking metrics
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        self.best_val_acc = 0.0
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.config.DEVICE), labels.to(self.config.DEVICE)
            
            self.optimizer.zero_grad()
            
            # Handle inception_v3 auxiliary outputs
            if isinstance(self.model, models.Inception3):
                outputs, aux_outputs = self.model(inputs)
                loss1 = self.criterion(outputs, labels)
                loss2 = self.criterion(aux_outputs, labels)
                loss = loss1 + 0.4 * loss2
            else:
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
            
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({'loss': loss.item(), 'acc': 100.*correct/total})
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in tqdm(self.val_loader, desc='Validation'):
                inputs, labels = inputs.to(self.config.DEVICE), labels.to(self.config.DEVICE)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc, all_preds, all_labels
    
    def train(self):
        """Full training loop"""
        print(f"\nTraining on {self.config.DEVICE}")
        print(f"Total parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(self.config.NUM_EPOCHS):
            print(f"\nEpoch {epoch+1}/{self.config.NUM_EPOCHS}")
            
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc, val_preds, val_labels = self.validate()
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.save_checkpoint('best_model.pth')
                print(f"New best model saved! Val Acc: {val_acc:.2f}%")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accs': self.train_accs,
            'val_accs': self.val_accs,
            'best_val_acc': self.best_val_acc
        }
    
    def save_checkpoint(self, filename):
        """Save model checkpoint"""
        os.makedirs(self.config.MODEL_DIR, exist_ok=True)
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
        }
        torch.save(checkpoint, os.path.join(self.config.MODEL_DIR, filename))


# Evaluation and Metrics
class Evaluator:
    """Evaluation class for comprehensive model assessment"""
    
    def __init__(self, model, test_loader, config):
        self.model = model.to(config.DEVICE)
        self.test_loader = test_loader
        self.config = config
    
    def evaluate(self):
        """Comprehensive evaluation"""
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        inference_times = []
        
        with torch.no_grad():
            for inputs, labels in tqdm(self.test_loader, desc='Evaluating'):
                inputs = inputs.to(self.config.DEVICE)
                
                start_time = time.time()
                outputs = self.model(inputs)
                inference_time = time.time() - start_time
                inference_times.append(inference_time)
                
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Calculate metrics
        accuracy = 100. * np.sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
        
        # Classification report
        report = classification_report(
            all_labels, all_preds,
            target_names=self.config.CLASS_NAMES,
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        
        # F1 scores
        f1_macro = f1_score(all_labels, all_preds, average='macro')
        f1_weighted = f1_score(all_labels, all_preds, average='weighted')
        
        # Average inference time
        avg_inference_time = np.mean(inference_times) * 1000  # ms
        
        results = {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'classification_report': report,
            'confusion_matrix': cm,
            'avg_inference_time': avg_inference_time
        }
        
        return results
    
    def plot_confusion_matrix(self, cm, save_path=None):
        """Plot confusion matrix"""
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.config.CLASS_NAMES,
                   yticklabels=self.config.CLASS_NAMES)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        plt.show()


# Model Comparison
class ModelComparator:
    """Compare multiple models"""
    
    def __init__(self, config):
        self.config = config
        self.results = {}
    
    def compare_models(self, train_loader, val_loader, test_loader):
        """Train and compare multiple models"""
        
        for model_name in self.config.MODELS:
            print(f"\n{'='*50}")
            print(f"Training {model_name.upper()}")
            print(f"{'='*50}")
            
            # Create model
            model = ModelFactory.create_model(
                model_name,
                len(self.config.CLASS_NAMES),
                pretrained=True
            )
            
            # Train
            trainer = Trainer(model, train_loader, val_loader, self.config)
            train_results = trainer.train()
            
            # Evaluate
            evaluator = Evaluator(model, test_loader, self.config)
            test_results = evaluator.evaluate()
            
            # Store results
            self.results[model_name] = {
                'train_results': train_results,
                'test_results': test_results,
                'model': model
            }
            
            print(f"\n{model_name} Test Results:")
            print(f"Accuracy: {test_results['accuracy']:.2f}%")
            print(f"F1 Score (Macro): {test_results['f1_macro']:.4f}")
            print(f"Avg Inference Time: {test_results['avg_inference_time']:.2f}ms")
        
        return self.results
    
    def plot_comparison(self):
        """Plot comparison of all models"""
        metrics = ['accuracy', 'f1_macro', 'avg_inference_time']
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for idx, metric in enumerate(metrics):
            models = list(self.results.keys())
            values = [self.results[m]['test_results'][metric] for m in models]
            
            axes[idx].bar(models, values, color='skyblue')
            axes[idx].set_title(f'{metric.replace("_", " ").title()}')
            axes[idx].set_ylabel('Value')
            axes[idx].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.RESULTS_DIR, 'model_comparison.png'))
        plt.show()


# Main execution
def main():
    """Main training pipeline - FULLY OPERATIONAL"""
    
    # 1. Create necessary folders
    os.makedirs(Config.MODEL_DIR, exist_ok=True)
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)
    
    # 2. Automatically find all folders (classes) in your data path
    print(f"Scanning dataset at: {Config.DATA_DIR}")
    all_folder_names = sorted([d for d in os.listdir(Config.DATA_DIR) 
                               if os.path.isdir(os.path.join(Config.DATA_DIR, d))])
    
    # Update Config with your actual class names
    Config.CLASS_NAMES = all_folder_names
    num_classes = len(Config.CLASS_NAMES)
    print(f"Found {num_classes} classes: {Config.CLASS_NAMES}")

    # 3. Collect all image paths and their labels
    image_paths = []
    labels = []
    
    for idx, folder in enumerate(Config.CLASS_NAMES):
        folder_path = os.path.join(Config.DATA_DIR, folder)
        for img_name in os.listdir(folder_path):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(folder_path, img_name))
                labels.append(idx)

    print(f"Total images found: {len(image_paths)}")

    # 4. Split Data (70% Train, 15% Val, 15% Test)
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths, labels, test_size=0.3, random_state=42, stratify=labels
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
    )

    # 5. Create PyTorch DataLoaders
    train_loader = DataLoader(
        CropDiseaseDataset(train_paths, train_labels, get_transforms('train')),
        batch_size=Config.BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        CropDiseaseDataset(val_paths, val_labels, get_transforms('val')),
        batch_size=Config.BATCH_SIZE
    )
    test_loader = DataLoader(
        CropDiseaseDataset(test_paths, test_labels, get_transforms('test')),
        batch_size=Config.BATCH_SIZE
    )

    # 6. Start Model Comparison & Training
    # To save time as a beginner, you can change Config.MODELS to just ['resnet50'] 
    # if you don't want to wait for 4 different models to train.
    comparator = ModelComparator(Config)
    results = comparator.compare_models(train_loader, val_loader, test_loader)
    
    # 7. Save Visual Results
    comparator.plot_comparison()
    print("\n✅ Training Pipeline Finished Successfully!")

if __name__ == '__main__':
    main()