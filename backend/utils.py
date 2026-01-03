"""
Utility Functions and Data Loading Scripts
Includes dataset preparation, preprocessing, and helper functions
"""

import os
import shutil
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
import cv2

# ============================================================================
# DATA LOADING AND PREPARATION
# ============================================================================

class PlantVillageDataLoader:
    """Load and prepare PlantVillage dataset"""
    
    def __init__(self, data_dir, class_names=None):
        self.data_dir = data_dir
        self.class_names = class_names
        self.image_paths = []
        self.labels = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        
    def load_data(self):
        """Load all images and labels from directory structure"""
        
        # Automatically detect classes if not provided
        if self.class_names is None:
            self.class_names = sorted([d for d in os.listdir(self.data_dir) 
                                      if os.path.isdir(os.path.join(self.data_dir, d))])
        
        # Create class mappings
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.class_names)}
        self.idx_to_class = {idx: cls_name for cls_name, idx in self.class_to_idx.items()}
        
        # Load image paths and labels
        for class_name in tqdm(self.class_names, desc="Loading classes"):
            class_dir = os.path.join(self.data_dir, class_name)
            class_idx = self.class_to_idx[class_name]
            
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(class_dir, img_name)
                    self.image_paths.append(img_path)
                    self.labels.append(class_idx)
        
        print(f"\nLoaded {len(self.image_paths)} images from {len(self.class_names)} classes")
        
        return self.image_paths, self.labels
    
    def get_class_distribution(self):
        """Get distribution of classes"""
        if not self.labels:
            self.load_data()
        
        distribution = Counter(self.labels)
        df = pd.DataFrame([
            {'Class': self.idx_to_class[idx], 'Count': count, 'Percentage': count/len(self.labels)*100}
            for idx, count in distribution.items()
        ])
        
        return df.sort_values('Count', ascending=False)
    
    def visualize_distribution(self, save_path=None):
        """Visualize class distribution"""
        dist = self.get_class_distribution()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Bar plot
        sns.barplot(data=dist, x='Count', y='Class', palette='viridis', ax=ax1)
        ax1.set_title('Class Distribution', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Number of Images')
        
        # Pie chart
        ax2.pie(dist['Count'], labels=dist['Class'], autopct='%1.1f%%', startangle=90)
        ax2.set_title('Class Percentage Distribution', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def split_data(self, train_size=0.7, val_size=0.15, test_size=0.15, 
                   random_state=42, stratify=True):
        """Split data into train, validation, and test sets"""
        
        if not self.image_paths:
            self.load_data()
        
        # Ensure splits sum to 1
        assert abs(train_size + val_size + test_size - 1.0) < 1e-5
        
        # First split: train and temp (val + test)
        X_train, X_temp, y_train, y_temp = train_test_split(
            self.image_paths, self.labels,
            train_size=train_size,
            random_state=random_state,
            stratify=self.labels if stratify else None
        )
        
        # Second split: val and test
        val_ratio = val_size / (val_size + test_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            train_size=val_ratio,
            random_state=random_state,
            stratify=y_temp if stratify else None
        )
        
        print(f"\nData split:")
        print(f"Train: {len(X_train)} images ({len(X_train)/len(self.image_paths)*100:.1f}%)")
        print(f"Val:   {len(X_val)} images ({len(X_val)/len(self.image_paths)*100:.1f}%)")
        print(f"Test:  {len(X_test)} images ({len(X_test)/len(self.image_paths)*100:.1f}%)")
        
        return {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test)
        }
    
    def save_split(self, splits, save_dir='./data/splits'):
        """Save data splits to disk"""
        os.makedirs(save_dir, exist_ok=True)
        
        for split_name, (paths, labels) in splits.items():
            split_data = {
                'image_paths': paths,
                'labels': labels,
                'class_names': self.class_names,
                'class_to_idx': self.class_to_idx
            }
            
            with open(os.path.join(save_dir, f'{split_name}_split.json'), 'w') as f:
                json.dump(split_data, f, indent=2)
        
        print(f"Splits saved to {save_dir}")


# ============================================================================
# CLASS IMBALANCE HANDLING
# ============================================================================

class ImbalanceHandler:
    """Handle class imbalance in dataset"""
    
    @staticmethod
    def get_class_weights(labels, mode='sqrt'):
        """Calculate class weights for weighted loss"""
        class_counts = Counter(labels)
        total_samples = len(labels)
        num_classes = len(class_counts)
        
        if mode == 'inverse':
            weights = {cls: total_samples / count for cls, count in class_counts.items()}
        elif mode == 'sqrt':
            weights = {cls: np.sqrt(total_samples / count) for cls, count in class_counts.items()}
        elif mode == 'balanced':
            weights = {cls: total_samples / (num_classes * count) for cls, count in class_counts.items()}
        
        # Normalize weights
        weight_sum = sum(weights.values())
        weights = {cls: w / weight_sum * num_classes for cls, w in weights.items()}
        
        return torch.FloatTensor([weights[i] for i in range(num_classes)])
    
    @staticmethod
    def get_weighted_sampler(labels):
        """Create weighted random sampler for DataLoader"""
        class_counts = Counter(labels)
        weights = [1.0 / class_counts[label] for label in labels]
        
        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(weights),
            replacement=True
        )
        
        return sampler


# ============================================================================
# IMAGE PREPROCESSING AND AUGMENTATION
# ============================================================================

class ImagePreprocessor:
    """Image preprocessing utilities"""
    
    @staticmethod
    def remove_background(image, threshold=240):
        """Remove white/light background from leaf image"""
        img_array = np.array(image)
        
        # Convert to grayscale for thresholding
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Create mask
        mask = gray < threshold
        
        # Apply mask
        img_array[~mask] = 255
        
        return Image.fromarray(img_array)
    
    @staticmethod
    def enhance_image(image, contrast=1.2, brightness=1.1):
        """Enhance image quality"""
        from PIL import ImageEnhance
        
        # Enhance contrast
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(contrast)
        
        # Enhance brightness
        enhancer = ImageEnhance.Brightness(image)
        image = enhancer.enhance(brightness)
        
        return image
    
    @staticmethod
    def remove_noise(image, kernel_size=5):
        """Remove noise using median filtering"""
        img_array = np.array(image)
        denoised = cv2.medianBlur(img_array, kernel_size)
        return Image.fromarray(denoised)


# ============================================================================
# VISUALIZATION UTILITIES
# ============================================================================

class Visualizer:
    """Visualization utilities"""
    
    @staticmethod
    def show_augmentations(image, transform, num_samples=9):
        """Visualize different augmentations"""
        fig, axes = plt.subplots(3, 3, figsize=(12, 12))
        axes = axes.ravel()
        
        for i in range(num_samples):
            augmented = transform(image)
            
            # Denormalize if normalized
            if isinstance(augmented, torch.Tensor):
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                augmented = augmented * std + mean
                augmented = augmented.permute(1, 2, 0).numpy()
                augmented = np.clip(augmented, 0, 1)
            
            axes[i].imshow(augmented)
            axes[i].axis('off')
            axes[i].set_title(f'Augmentation {i+1}')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_training_history(history, save_path=None):
        """Plot training history"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(history['train_losses']) + 1)
        
        # Loss curves
        ax1.plot(epochs, history['train_losses'], 'b-', label='Train Loss', linewidth=2)
        ax1.plot(epochs, history['val_losses'], 'r-', label='Val Loss', linewidth=2)
        ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy curves
        ax2.plot(epochs, history['train_accs'], 'b-', label='Train Acc', linewidth=2)
        ax2.plot(epochs, history['val_accs'], 'r-', label='Val Acc', linewidth=2)
        ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Loss difference
        loss_diff = [abs(t - v) for t, v in zip(history['train_losses'], history['val_losses'])]
        ax3.plot(epochs, loss_diff, 'g-', linewidth=2)
        ax3.set_title('Train-Val Loss Difference', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('|Train Loss - Val Loss|')
        ax3.grid(True, alpha=0.3)
        
        # Accuracy difference
        acc_diff = [abs(t - v) for t, v in zip(history['train_accs'], history['val_accs'])]
        ax4.plot(epochs, acc_diff, 'orange', linewidth=2)
        ax4.set_title('Train-Val Accuracy Difference', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('|Train Acc - Val Acc| (%)')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def show_sample_predictions(model, dataset, device, num_samples=16, class_names=None):
        """Show sample predictions"""
        model.eval()
        
        fig, axes = plt.subplots(4, 4, figsize=(16, 16))
        axes = axes.ravel()
        
        indices = np.random.choice(len(dataset), num_samples, replace=False)
        
        with torch.no_grad():
            for i, idx in enumerate(indices):
                image, label = dataset[idx]
                
                # Predict
                output = model(image.unsqueeze(0).to(device))
                _, predicted = output.max(1)
                prob = torch.softmax(output, dim=1)[0, predicted].item()
                
                # Display
                img_display = image.permute(1, 2, 0).cpu().numpy()
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img_display = img_display * std + mean
                img_display = np.clip(img_display, 0, 1)
                
                axes[i].imshow(img_display)
                axes[i].axis('off')
                
                true_label = class_names[label] if class_names else str(label)
                pred_label = class_names[predicted.item()] if class_names else str(predicted.item())
                
                color = 'green' if label == predicted.item() else 'red'
                axes[i].set_title(f'True: {true_label}\nPred: {pred_label} ({prob:.2%})',
                                 color=color, fontsize=10)
        
        plt.tight_layout()
        plt.show()


# ============================================================================
# MODEL UTILITIES
# ============================================================================

class ModelUtils:
    """Model utility functions"""
    
    @staticmethod
    def count_parameters(model):
        """Count model parameters"""
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Non-trainable parameters: {total_params - trainable_params:,}")
        
        return total_params, trainable_params
    
    @staticmethod
    def freeze_layers(model, num_layers_to_freeze):
        """Freeze first N layers for fine-tuning"""
        layers = list(model.children())
        
        for layer in layers[:num_layers_to_freeze]:
            for param in layer.parameters():
                param.requires_grad = False
        
        print(f"Froze first {num_layers_to_freeze} layers")
    
    @staticmethod
    def get_learning_rate(optimizer):
        """Get current learning rate"""
        for param_group in optimizer.param_groups:
            return param_group['lr']
    
    @staticmethod
    def save_model_summary(model, save_path='model_summary.txt'):
        """Save model architecture to file"""
        with open(save_path, 'w') as f:
            f.write(str(model))
            f.write('\n\n')
            total, trainable = ModelUtils.count_parameters(model)
            f.write(f"Total parameters: {total:,}\n")
            f.write(f"Trainable parameters: {trainable:,}\n")


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == '__main__':
    # Example: Load and prepare dataset
    data_dir = './data/plantvillage'
    
    if os.path.exists(data_dir):
        # Initialize loader
        loader = PlantVillageDataLoader(data_dir)
        
        # Load data
        image_paths, labels = loader.load_data()
        
        # Show distribution
        distribution = loader.get_class_distribution()
        print("\nClass Distribution:")
        print(distribution)
        
        # Visualize distribution
        loader.visualize_distribution(save_path='class_distribution.png')
        
        # Split data
        splits = loader.split_data(train_size=0.7, val_size=0.15, test_size=0.15)
        
        # Save splits
        loader.save_split(splits)
        
        # Calculate class weights
        weights = ImbalanceHandler.get_class_weights(labels, mode='sqrt')
        print(f"\nClass weights: {weights}")
        
    else:
        print(f"Data directory not found: {data_dir}")
        print("Please download the PlantVillage dataset first")