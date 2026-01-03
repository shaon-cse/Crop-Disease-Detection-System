import React, { useState, useRef, useEffect } from 'react';
import { Upload, Camera, X, AlertCircle, CheckCircle, Info, BarChart3, Leaf } from 'lucide-react';

const CropDiseaseDetection = () => {
  const [selectedImage, setSelectedImage] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [cameraActive, setCameraActive] = useState(false);
  const [modelStats, setModelStats] = useState(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const fileInputRef = useRef(null);

  // Disease information database
  const diseaseInfo = {
    'Tomato_Late_blight': {
      severity: 'High',
      description: 'Fungal disease causing water-soaked spots on leaves',
      treatment: 'Apply copper-based fungicides, remove infected plants',
      prevention: 'Ensure good air circulation, avoid overhead watering'
    },
    'Tomato_Early_blight': {
      severity: 'Medium',
      description: 'Fungal disease with target-like spots on older leaves',
      treatment: 'Apply chlorothalonil or copper fungicides',
      prevention: 'Crop rotation, remove plant debris, mulching'
    },
    'Tomato_Bacterial_spot': {
      severity: 'Medium',
      description: 'Bacterial infection causing dark spots with yellow halos',
      treatment: 'Copper-based bactericides, remove infected parts',
      prevention: 'Use disease-free seeds, avoid working in wet conditions'
    },
    'Tomato_Leaf_Mold': {
      severity: 'Medium',
      description: 'Fungal disease with pale spots and olive-green mold',
      treatment: 'Improve ventilation, apply fungicides',
      prevention: 'Reduce humidity, space plants properly'
    },
    'Potato_Late_blight': {
      severity: 'High',
      description: 'Devastating fungal disease causing rapid plant death',
      treatment: 'Systemic fungicides, destroy infected plants',
      prevention: 'Plant resistant varieties, monitor weather conditions'
    },
    'Potato_Early_blight': {
      severity: 'Medium',
      description: 'Fungal disease with concentric ring patterns',
      treatment: 'Fungicide application, remove infected foliage',
      prevention: 'Crop rotation, proper fertilization'
    },
    'Pepper_Bacterial_spot': {
      severity: 'Medium',
      description: 'Bacterial spots on leaves and fruit',
      treatment: 'Copper sprays, prune infected areas',
      prevention: 'Use certified seeds, avoid overhead irrigation'
    },
    'Corn_Common_rust': {
      severity: 'Low',
      description: 'Fungal disease with rust-colored pustules',
      treatment: 'Fungicide if severe, usually tolerant',
      prevention: 'Plant resistant hybrids, monitor early'
    },
    'Healthy': {
      severity: 'None',
      description: 'Plant appears healthy with no visible disease symptoms',
      treatment: 'No treatment needed',
      prevention: 'Continue good agricultural practices'
    }
  };

  // Simulated model performance stats
  useEffect(() => {
    setModelStats({
      models: [
        { name: 'ResNet50', accuracy: 96.8, f1Score: 95.2, params: '23.5M' },
        { name: 'EfficientNetB0', accuracy: 97.5, f1Score: 96.8, params: '4.0M' },
        { name: 'MobileNetV2', accuracy: 95.3, f1Score: 94.1, params: '2.2M' }
      ],
      selectedModel: 'EfficientNetB0'
    });
  }, []);

  const handleFileSelect = (e) => {
    const file = e.target.files[0];
    if (file && file.type.startsWith('image/')) {
      setSelectedImage(file);
      const url = URL.createObjectURL(file);
      setPreviewUrl(url);
      setPrediction(null);
    }
  };

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ 
        video: { facingMode: 'environment' } 
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        setCameraActive(true);
      }
    } catch (err) {
      alert('Camera access denied or not available');
    }
  };

  const capturePhoto = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (video && canvas) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(video, 0, 0);
      canvas.toBlob((blob) => {
        const file = new File([blob], 'camera-capture.jpg', { type: 'image/jpeg' });
        setSelectedImage(file);
        setPreviewUrl(canvas.toDataURL());
        stopCamera();
        setPrediction(null);
      }, 'image/jpeg');
    }
  };

  const stopCamera = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const tracks = videoRef.current.srcObject.getTracks();
      tracks.forEach(track => track.stop());
      videoRef.current.srcObject = null;
      setCameraActive(false);
    }
  };

  const simulatePrediction = () => {
    setLoading(true);
    
    // Simulate API call with realistic delay
    setTimeout(() => {
      const diseases = [
        'Tomato_Late_blight', 'Tomato_Early_blight', 'Tomato_Bacterial_spot',
        'Tomato_Leaf_Mold', 'Potato_Late_blight', 'Potato_Early_blight',
        'Pepper_Bacterial_spot', 'Corn_Common_rust', 'Healthy'
      ];
      
      // Simulate realistic prediction with confidence scores
      const mainDisease = diseases[Math.floor(Math.random() * diseases.length)];
      const mainConfidence = 0.75 + Math.random() * 0.24;
      
      const topPredictions = [
        { class: mainDisease, confidence: mainConfidence }
      ];
      
      // Add 2-3 other predictions with lower confidence
      const otherDiseases = diseases.filter(d => d !== mainDisease);
      const numOther = 2 + Math.floor(Math.random() * 2);
      let remainingConf = 1 - mainConfidence;
      
      for (let i = 0; i < numOther && i < otherDiseases.length; i++) {
        const conf = remainingConf * (0.3 + Math.random() * 0.5);
        topPredictions.push({
          class: otherDiseases[i],
          confidence: conf
        });
        remainingConf -= conf;
      }
      
      // Generate Grad-CAM heatmap data (simulated)
      const heatmapData = generateHeatmap();
      
      setPrediction({
        topPredictions: topPredictions.sort((a, b) => b.confidence - a.confidence),
        heatmap: heatmapData,
        processingTime: (0.5 + Math.random() * 0.5).toFixed(2)
      });
      setLoading(false);
    }, 1500);
  };

  const generateHeatmap = () => {
    // Simulate Grad-CAM heatmap overlay
    const canvas = document.createElement('canvas');
    canvas.width = 224;
    canvas.height = 224;
    const ctx = canvas.getContext('2d');
    
    // Create gradient overlay
    const gradient = ctx.createRadialGradient(112, 112, 30, 112, 112, 100);
    gradient.addColorStop(0, 'rgba(255, 0, 0, 0.6)');
    gradient.addColorStop(0.5, 'rgba(255, 165, 0, 0.3)');
    gradient.addColorStop(1, 'rgba(255, 255, 0, 0)');
    
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, 224, 224);
    
    return canvas.toDataURL();
  };

  const clearImage = () => {
    setSelectedImage(null);
    setPreviewUrl(null);
    setPrediction(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const getSeverityColor = (severity) => {
    switch (severity) {
      case 'High': return 'text-red-600 bg-red-50';
      case 'Medium': return 'text-yellow-600 bg-yellow-50';
      case 'Low': return 'text-blue-600 bg-blue-50';
      default: return 'text-green-600 bg-green-50';
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-green-50 via-emerald-50 to-teal-50">
      <div className="max-w-7xl mx-auto p-6">
        {/* Header */}
        <div className="text-center mb-8">
          <div className="flex items-center justify-center gap-3 mb-4">
            <div className="bg-green-600 p-3 rounded-xl">
              <Leaf className="w-8 h-8 text-white" />
            </div>
            <h1 className="text-4xl font-bold text-gray-800">
              Crop Disease Detection System
            </h1>
          </div>
          <p className="text-gray-600 text-lg">
            AI-powered plant disease identification using deep learning
          </p>
          <div className="mt-4 inline-flex items-center gap-2 bg-white px-4 py-2 rounded-lg shadow-sm">
            <CheckCircle className="w-5 h-5 text-green-600" />
            <span className="text-sm text-gray-700">
              Model: <span className="font-semibold">{modelStats?.selectedModel}</span> | 
              Accuracy: <span className="font-semibold">{modelStats?.models[1]?.accuracy}%</span>
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left Panel - Upload/Camera */}
          <div className="lg:col-span-1">
            <div className="bg-white rounded-xl shadow-lg p-6">
              <h2 className="text-xl font-semibold mb-4 text-gray-800">Image Input</h2>
              
              {!cameraActive && !previewUrl && (
                <div className="space-y-4">
                  <div
                    onClick={() => fileInputRef.current?.click()}
                    className="border-2 border-dashed border-gray-300 rounded-lg p-8 text-center cursor-pointer hover:border-green-500 hover:bg-green-50 transition"
                  >
                    <Upload className="w-12 h-12 mx-auto mb-3 text-gray-400" />
                    <p className="text-gray-600 font-medium">Click to upload leaf image</p>
                    <p className="text-sm text-gray-500 mt-1">PNG, JPG up to 10MB</p>
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="image/*"
                      onChange={handleFileSelect}
                      className="hidden"
                    />
                  </div>

                  <button
                    onClick={startCamera}
                    className="w-full flex items-center justify-center gap-2 bg-gradient-to-r from-green-600 to-emerald-600 text-white py-3 rounded-lg hover:from-green-700 hover:to-emerald-700 transition"
                  >
                    <Camera className="w-5 h-5" />
                    Use Camera
                  </button>
                </div>
              )}

              {cameraActive && (
                <div className="space-y-4">
                  <div className="relative rounded-lg overflow-hidden bg-black">
                    <video
                      ref={videoRef}
                      autoPlay
                      playsInline
                      className="w-full"
                    />
                  </div>
                  <div className="flex gap-2">
                    <button
                      onClick={capturePhoto}
                      className="flex-1 bg-green-600 text-white py-2 rounded-lg hover:bg-green-700 transition"
                    >
                      Capture
                    </button>
                    <button
                      onClick={stopCamera}
                      className="flex-1 bg-gray-600 text-white py-2 rounded-lg hover:bg-gray-700 transition"
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              )}

              {previewUrl && (
                <div className="space-y-4">
                  <div className="relative">
                    <img
                      src={previewUrl}
                      alt="Preview"
                      className="w-full rounded-lg shadow-md"
                    />
                    <button
                      onClick={clearImage}
                      className="absolute top-2 right-2 bg-red-500 text-white p-2 rounded-full hover:bg-red-600 transition"
                    >
                      <X className="w-4 h-4" />
                    </button>
                  </div>

                  <button
                    onClick={simulatePrediction}
                    disabled={loading}
                    className="w-full bg-gradient-to-r from-green-600 to-emerald-600 text-white py-3 rounded-lg hover:from-green-700 hover:to-emerald-700 transition disabled:opacity-50 font-medium"
                  >
                    {loading ? 'Analyzing...' : 'Detect Disease'}
                  </button>
                </div>
              )}

              <canvas ref={canvasRef} className="hidden" />
            </div>

            {/* Model Stats */}
            {modelStats && (
              <div className="bg-white rounded-xl shadow-lg p-6 mt-6">
                <div className="flex items-center gap-2 mb-4">
                  <BarChart3 className="w-5 h-5 text-green-600" />
                  <h3 className="font-semibold text-gray-800">Model Performance</h3>
                </div>
                <div className="space-y-3">
                  {modelStats.models.map((model, idx) => (
                    <div
                      key={idx}
                      className={`p-3 rounded-lg border-2 ${
                        model.name === modelStats.selectedModel
                          ? 'border-green-500 bg-green-50'
                          : 'border-gray-200'
                      }`}
                    >
                      <div className="flex justify-between items-start mb-2">
                        <span className="font-medium text-sm text-gray-800">
                          {model.name}
                        </span>
                        <span className="text-xs text-gray-500">{model.params}</span>
                      </div>
                      <div className="flex gap-4 text-xs text-gray-600">
                        <span>Acc: {model.accuracy}%</span>
                        <span>F1: {model.f1Score}%</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Right Panel - Results */}
          <div className="lg:col-span-2">
            {!prediction && !loading && (
              <div className="bg-white rounded-xl shadow-lg p-12 text-center">
                <Info className="w-16 h-16 mx-auto mb-4 text-gray-300" />
                <h3 className="text-xl font-semibold text-gray-600 mb-2">
                  No Analysis Yet
                </h3>
                <p className="text-gray-500">
                  Upload or capture a leaf image to detect diseases
                </p>
              </div>
            )}

            {loading && (
              <div className="bg-white rounded-xl shadow-lg p-12 text-center">
                <div className="animate-spin rounded-full h-16 w-16 border-4 border-green-600 border-t-transparent mx-auto mb-4" />
                <p className="text-gray-600 font-medium">
                  Analyzing image with deep learning model...
                </p>
              </div>
            )}

            {prediction && (
              <div className="space-y-6">
                {/* Main Prediction */}
                <div className="bg-white rounded-xl shadow-lg p-6">
                  <h2 className="text-2xl font-bold mb-4 text-gray-800">
                    Detection Results
                  </h2>
                  
                  <div className="mb-6">
                    {prediction.topPredictions.slice(0, 1).map((pred, idx) => {
                      const info = diseaseInfo[pred.class] || diseaseInfo['Healthy'];
                      return (
                        <div key={idx} className="border-l-4 border-green-600 pl-4">
                          <div className="flex items-center gap-3 mb-2">
                            <h3 className="text-2xl font-bold text-gray-800">
                              {pred.class.replace(/_/g, ' ')}
                            </h3>
                            <span className={`px-3 py-1 rounded-full text-sm font-medium ${getSeverityColor(info.severity)}`}>
                              {info.severity} Risk
                            </span>
                          </div>
                          <div className="flex items-center gap-2 mb-3">
                            <div className="flex-1 bg-gray-200 rounded-full h-3 overflow-hidden">
                              <div
                                className="bg-gradient-to-r from-green-500 to-emerald-600 h-full rounded-full transition-all duration-500"
                                style={{ width: `${pred.confidence * 100}%` }}
                              />
                            </div>
                            <span className="font-bold text-green-600">
                              {(pred.confidence * 100).toFixed(1)}%
                            </span>
                          </div>
                          <p className="text-gray-600 mb-4">{info.description}</p>
                        </div>
                      );
                    })}
                  </div>

                  {/* Alternative Predictions */}
                  <div className="mb-6">
                    <h4 className="font-semibold text-gray-700 mb-3">
                      Alternative Predictions
                    </h4>
                    <div className="space-y-2">
                      {prediction.topPredictions.slice(1, 4).map((pred, idx) => (
                        <div key={idx} className="flex items-center gap-3">
                          <span className="text-sm text-gray-600 w-40">
                            {pred.class.replace(/_/g, ' ')}
                          </span>
                          <div className="flex-1 bg-gray-200 rounded-full h-2">
                            <div
                              className="bg-gray-400 h-full rounded-full"
                              style={{ width: `${pred.confidence * 100}%` }}
                            />
                          </div>
                          <span className="text-sm text-gray-600 w-12 text-right">
                            {(pred.confidence * 100).toFixed(1)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="text-sm text-gray-500 pt-4 border-t">
                    Processing time: {prediction.processingTime}s
                  </div>
                </div>

                {/* Disease Information */}
                {prediction.topPredictions[0] && (
                  <div className="bg-white rounded-xl shadow-lg p-6">
                    <h3 className="text-xl font-bold mb-4 text-gray-800">
                      Disease Information & Management
                    </h3>
                    
                    {(() => {
                      const info = diseaseInfo[prediction.topPredictions[0].class] || diseaseInfo['Healthy'];
                      return (
                        <div className="space-y-4">
                          <div className="bg-blue-50 border-l-4 border-blue-500 p-4 rounded">
                            <div className="flex items-start gap-3">
                              <AlertCircle className="w-5 h-5 text-blue-600 mt-0.5" />
                              <div>
                                <h4 className="font-semibold text-blue-900 mb-1">
                                  Treatment
                                </h4>
                                <p className="text-blue-800 text-sm">{info.treatment}</p>
                              </div>
                            </div>
                          </div>

                          <div className="bg-green-50 border-l-4 border-green-500 p-4 rounded">
                            <div className="flex items-start gap-3">
                              <CheckCircle className="w-5 h-5 text-green-600 mt-0.5" />
                              <div>
                                <h4 className="font-semibold text-green-900 mb-1">
                                  Prevention
                                </h4>
                                <p className="text-green-800 text-sm">{info.prevention}</p>
                              </div>
                            </div>
                          </div>
                        </div>
                      );
                    })()}
                  </div>
                )}

                {/* Grad-CAM Visualization */}
                <div className="bg-white rounded-xl shadow-lg p-6">
                  <h3 className="text-xl font-bold mb-4 text-gray-800">
                    AI Attention Map (Grad-CAM)
                  </h3>
                  <p className="text-sm text-gray-600 mb-4">
                    Highlighted regions show where the model focused for disease detection
                  </p>
                  <div className="grid grid-cols-2 gap-4">
                    <div>
                      <p className="text-sm font-medium text-gray-700 mb-2">Original Image</p>
                      <img
                        src={previewUrl}
                        alt="Original"
                        className="w-full rounded-lg border-2 border-gray-200"
                      />
                    </div>
                    <div>
                      <p className="text-sm font-medium text-gray-700 mb-2">Attention Heatmap</p>
                      <div className="relative">
                        <img
                          src={previewUrl}
                          alt="Heatmap base"
                          className="w-full rounded-lg border-2 border-gray-200"
                        />
                        <img
                          src={prediction.heatmap}
                          alt="Heatmap overlay"
                          className="absolute inset-0 w-full h-full rounded-lg opacity-60 mix-blend-multiply"
                        />
                      </div>
                    </div>
                  </div>
                  <div className="mt-4 flex items-center justify-center gap-4 text-xs text-gray-600">
                    <div className="flex items-center gap-2">
                      <div className="w-4 h-4 bg-red-500 rounded" />
                      <span>High attention</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <div className="w-4 h-4 bg-yellow-500 rounded" />
                      <span>Medium attention</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <div className="w-4 h-4 bg-green-500 rounded" />
                      <span>Low attention</span>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Footer Info */}
        <div className="mt-8 bg-white rounded-xl shadow-lg p-6">
          <h3 className="font-semibold text-gray-800 mb-3">About This System</h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 text-sm text-gray-600">
            <div>
              <h4 className="font-medium text-gray-800 mb-2">Technology</h4>
              <p>Built with PyTorch and transfer learning using EfficientNet architecture. Trained on PlantVillage dataset with 50,000+ images.</p>
            </div>
            <div>
              <h4 className="font-medium text-gray-800 mb-2">Supported Crops</h4>
              <p>Tomato, Potato, Pepper, and Corn. Detects 15+ disease types including bacterial, fungal, and viral infections.</p>
            </div>
            <div>
              <h4 className="font-medium text-gray-800 mb-2">Best Practices</h4>
              <p>For best results, capture clear images in good lighting with the infected area visible. Use multiple angles if unsure.</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default CropDiseaseDetection;