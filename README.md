# Brain Tumor Segmentation Pipeline

A complete modular pipeline for brain tumor segmentation using U-Net deep learning architecture.

## Overview

This pipeline provides a complete end-to-end solution for brain tumor segmentation from MRI scans. It includes data preprocessing, U-Net model architecture, training, and visualization components.

## Features

- **Modular Design**: Each component is a separate function for easy reuse and testing
- **Complete U-Net Implementation**: Full U-Net architecture with encoder-decoder structure
- **Data Preprocessing**: Automatic image loading, resizing, and normalization
- **Synthetic Data Generation**: Creates demo data when real MRI data is not available
- **Training Pipeline**: Complete training loop with callbacks and model saving
- **Visualization**: Side-by-side comparison of original images, true masks, and predictions
- **IoU Metrics**: Intersection over Union evaluation for segmentation quality

## Requirements

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Required packages:
- numpy>=1.21.0
- matplotlib>=3.5.0
- scikit-learn>=1.0.0
- opencv-python>=4.5.0
- tensorflow>=2.8.0

## Usage

### Quick Start

Simply run the complete pipeline:

```bash
python3 brain_tumor_segmentation_pipeline.py
```

### Custom Data

To use your own MRI data:

1. Create two directories:
   - `data/images/` - Place your MRI scan images here
   - `data/masks/` - Place corresponding segmentation masks here

2. Update the data directories in the `main_pipeline()` function:
   ```python
   image_dir = "path/to/your/images"
   mask_dir = "path/to/your/masks"
   ```

3. Run the pipeline

### Individual Function Usage

You can also use individual functions for specific tasks:

```python
import brain_tumor_segmentation_pipeline as bts

# Load and preprocess data
images, masks = bts.load_and_preprocess_data("images/", "masks/")

# Build model
model = bts.build_unet_model(input_size=(128, 128, 1))

# Train model
history = bts.train_model(model, X_train, y_train, X_val, y_val)

# Visualize results
bts.visualize_prediction(model, test_image, test_mask)
```

## Pipeline Functions

### 1. `load_and_preprocess_data(image_dir, mask_dir, target_size=(128, 128))`
- Loads MRI images and masks from specified directories
- Resizes images to target size
- Normalizes pixel values (images: 0-1, masks: binary 0/1)
- Returns preprocessed NumPy arrays
- Automatically generates synthetic data if no real data is found

### 2. `build_unet_model(input_size=(128, 128, 1))`
- Constructs complete U-Net architecture
- Includes encoder (contracting path) and decoder (expansive path)
- Uses skip connections for feature preservation
- Compiles with Adam optimizer and binary crossentropy loss
- Returns compiled Keras model

### 3. `train_model(model, X_train, y_train, X_val, y_val, epochs=25)`
- Trains the U-Net model on provided data
- Includes callbacks for model checkpointing and early stopping
- Saves best model weights during training
- Returns training history for analysis

### 4. `visualize_prediction(model, image, true_mask)`
- Creates side-by-side visualization of results
- Shows original image, ground truth mask, and predicted mask
- Calculates and displays IoU score
- Uses matplotlib for clear visualization

### 5. `main_pipeline()`
- Orchestrates the complete workflow
- Calls all functions in correct order
- Handles data splitting and visualization
- Provides comprehensive pipeline execution

## Model Architecture

The U-Net model includes:
- **Encoder**: 4 contracting blocks with max pooling
- **Bottleneck**: Dense feature representation
- **Decoder**: 4 expanding blocks with upsampling
- **Skip Connections**: Preserve spatial information
- **Output**: Single channel sigmoid activation for binary segmentation

Total parameters: ~31 million

## Output Files

The pipeline generates:
- `unet_brain_tumor.h5` - Final trained model weights
- `unet_brain_tumor_best.h5` - Best model weights during training
- Training history plots (loss and IoU curves)
- Prediction visualizations

## Synthetic Data

When real MRI data is not available, the pipeline automatically generates synthetic brain-like images with random tumor locations. This allows you to test the complete pipeline functionality.

## Performance

The model uses:
- **Loss Function**: Binary crossentropy
- **Optimizer**: Adam (learning rate: 1e-4)
- **Metrics**: Mean IoU (Intersection over Union)
- **Batch Size**: 16
- **Default Epochs**: 25

## GPU Support

The pipeline automatically uses GPU if available through TensorFlow. CPU training is also supported but will be slower.

## License

This project is provided as-is for educational and research purposes.