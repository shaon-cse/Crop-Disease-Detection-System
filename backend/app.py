"""
Crop Disease Detection API - Flask Backend
Provides REST API for disease prediction with Grad-CAM visualization
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import io
import base64
import numpy as np
import cv2
from typing import Dict, List, Tuple
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
class Config:
    MODEL_PATH = './models/best_efficientnet_b0.pth'
    MODEL_ARCHITECTURE = 'efficientnet_b0'
    IMG_SIZE = 224
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    CLASS_NAMES = [
        'Tomato_Late_blight', 'Tomato_Early_blight', 'Tomato_Bacterial_spot',
        'Tomato_Leaf_Mold', 'Potato_Late_blight', 'Potato_Early_blight',
        'Pepper_Bacterial_spot', 'Corn_Common_rust', 'Healthy'
    ]
    
    DISEASE_INFO = {
        'Tomato_Late_blight': {
            'severity': 'High',
            'description': 'Fungal disease causing water-soaked spots on leaves',
            'treatment': 'Apply copper-based fungicides, remove infected plants',
            'prevention': 'Ensure good air circulation, avoid overhead watering'
        },
        'Tomato_Early_blight': {
            'severity': 'Medium',
            'description': 'Fungal disease with target-like spots on older leaves',
            'treatment': 'Apply chlorothalonil or copper fungicides',
            'prevention': 'Crop rotation, remove plant debris, mulching'
        },
        'Healthy': {
            'severity': 'None',
            'description': 'Plant appears healthy with no visible disease symptoms',
            'treatment': 'No treatment needed',
            'prevention': 'Continue good agricultural practices'
        }
        # Add more disease info as needed
    }


# Model Loading and Initialization
class ModelLoader:
    """Load and manage the trained model"""
    
    def __init__(self, config):
        self.config = config
        self.model = None
        self.transform = self._get_transform()
        self.load_model()
    
    def _get_transform(self):
        """Get image preprocessing transform"""
        return transforms.Compose([
            transforms.Resize((self.config.IMG_SIZE, self.config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def load_model(self):
        """Load the trained model"""
        try:
            # Create model architecture
            if self.config.MODEL_ARCHITECTURE == 'efficientnet_b0':
                self.model = models.efficientnet_b0(pretrained=False)
                num_ftrs = self.model.classifier[1].in_features
                self.model.classifier = nn.Sequential(
                    nn.Dropout(0.4),
                    nn.Linear(num_ftrs, len(self.config.CLASS_NAMES))
                )
            elif self.config.MODEL_ARCHITECTURE == 'resnet50':
                self.model = models.resnet50(pretrained=False)
                num_ftrs = self.model.fc.in_features
                self.model.fc = nn.Sequential(
                    nn.Dropout(0.5),
                    nn.Linear(num_ftrs, len(self.config.CLASS_NAMES))
                )
            
            # Load weights
            checkpoint = torch.load(self.config.MODEL_PATH, 
                                   map_location=self.config.DEVICE)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.to(self.config.DEVICE)
            self.model.eval()
            
            logger.info(f"Model loaded successfully on {self.config.DEVICE}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            # For demo purposes, use a pretrained model without loading weights
            self.model = models.efficientnet_b0(pretrained=True)
            num_ftrs = self.model.classifier[1].in_features
            self.model.classifier = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(num_ftrs, len(self.config.CLASS_NAMES))
            )
            self.model.to(self.config.DEVICE)
            self.model.eval()
            logger.warning("Using pretrained model without custom weights")


# Grad-CAM Implementation
class GradCAM:
    """Grad-CAM for visual explanations"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def generate_cam(self, input_tensor, class_idx):
        """Generate Grad-CAM heatmap"""
        # Forward pass
        output = self.model(input_tensor)
        
        # Backward pass
        self.model.zero_grad()
        class_loss = output[0, class_idx]
        class_loss.backward()
        
        # Generate CAM
        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = torch.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.squeeze().cpu().numpy()
    
    def overlay_heatmap(self, image, heatmap, alpha=0.4):
        """Overlay heatmap on original image"""
        # Resize heatmap to match image size
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Overlay
        overlayed = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        
        return overlayed


# Prediction Service
class PredictionService:
    """Service for making predictions"""
    
    def __init__(self, model_loader, config):
        self.model_loader = model_loader
        self.config = config
        
        # Get target layer for Grad-CAM
        if config.MODEL_ARCHITECTURE == 'efficientnet_b0':
            target_layer = model_loader.model.features[-1]
        elif config.MODEL_ARCHITECTURE == 'resnet50':
            target_layer = model_loader.model.layer4[-1]
        
        self.grad_cam = GradCAM(model_loader.model, target_layer)
    
    def predict(self, image: Image.Image, return_gradcam: bool = True) -> Dict:
        """Make prediction on image"""
        import time
        start_time = time.time()
        
        # Preprocess image
        input_tensor = self.model_loader.transform(image).unsqueeze(0)
        input_tensor = input_tensor.to(self.config.DEVICE)
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model_loader.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
        
        # Get top predictions
        top_k = min(5, len(self.config.CLASS_NAMES))
        top_probs, top_indices = torch.topk(probabilities, top_k)
        
        predictions = []
        for prob, idx in zip(top_probs, top_indices):
            class_name = self.config.CLASS_NAMES[idx.item()]
            predictions.append({
                'class': class_name,
                'confidence': float(prob.item()),
                'info': self.config.DISEASE_INFO.get(class_name, {})
            })
        
        # Generate Grad-CAM
        gradcam_image = None
        if return_gradcam and predictions:
            top_class_idx = top_indices[0].item()
            cam = self.grad_cam.generate_cam(input_tensor, top_class_idx)
            
            # Convert original image to numpy array
            img_array = np.array(image.resize((self.config.IMG_SIZE, 
                                              self.config.IMG_SIZE)))
            
            # Overlay heatmap
            overlayed = self.grad_cam.overlay_heatmap(img_array, cam)
            
            # Convert to base64
            _, buffer = cv2.imencode('.png', overlayed)
            gradcam_image = base64.b64encode(buffer).decode('utf-8')
        
        inference_time = time.time() - start_time
        
        return {
            'predictions': predictions,
            'gradcam_image': gradcam_image,
            'inference_time': inference_time
        }


# Initialize services
config = Config()
model_loader = ModelLoader(config)
prediction_service = PredictionService(model_loader, config)


# API Endpoints
@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model': config.MODEL_ARCHITECTURE,
        'device': str(config.DEVICE)
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Prediction endpoint"""
    try:
        # Check if image is provided
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        
        # Read and process image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Get prediction
        include_gradcam = request.args.get('gradcam', 'true').lower() == 'true'
        result = prediction_service.predict(image, return_gradcam=include_gradcam)
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/predict/base64', methods=['POST'])
def predict_base64():
    """Prediction endpoint for base64 encoded images"""
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400
        
        # Decode base64 image
        image_data = base64.b64decode(data['image'].split(',')[-1])
        image = Image.open(io.BytesIO(image_data)).convert('RGB')
        
        # Get prediction
        include_gradcam = data.get('gradcam', True)
        result = prediction_service.predict(image, return_gradcam=include_gradcam)
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/classes', methods=['GET'])
def get_classes():
    """Get available classes"""
    return jsonify({
        'classes': config.CLASS_NAMES,
        'count': len(config.CLASS_NAMES)
    })


@app.route('/disease_info/<disease_name>', methods=['GET'])
def get_disease_info(disease_name):
    """Get information about a specific disease"""
    info = config.DISEASE_INFO.get(disease_name)
    if info:
        return jsonify({
            'disease': disease_name,
            'info': info
        })
    else:
        return jsonify({'error': 'Disease not found'}), 404


# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500


# Run the app
if __name__ == '__main__':
    logger.info("Starting Crop Disease Detection API...")
    logger.info(f"Model: {config.MODEL_ARCHITECTURE}")
    logger.info(f"Device: {config.DEVICE}")
    logger.info(f"Classes: {len(config.CLASS_NAMES)}")
    
    app.run(host='0.0.0.0', port=5000, debug=True)