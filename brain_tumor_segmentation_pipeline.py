#!/usr/bin/env python3
"""
Brain Tumor Segmentation Pipeline
A complete modular pipeline for brain tumor segmentation using U-Net architecture.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import cv2
from glob import glob
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import binary_crossentropy
from tensorflow.keras.metrics import MeanIoU
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


def load_and_preprocess_data(image_dir, mask_dir, target_size=(128, 128)):
    """
    Load and preprocess MRI images and corresponding masks.
    
    Args:
        image_dir (str): Directory containing MRI images
        mask_dir (str): Directory containing segmentation masks
        target_size (tuple): Target size for resizing images (height, width)
    
    Returns:
        tuple: (images, masks) as NumPy arrays
    """
    print("Loading and preprocessing data...")
    
    # Get all image and mask file paths
    image_paths = sorted(glob(os.path.join(image_dir, "*.jpg")) + 
                        glob(os.path.join(image_dir, "*.png")) + 
                        glob(os.path.join(image_dir, "*.tif")))
    mask_paths = sorted(glob(os.path.join(mask_dir, "*.jpg")) + 
                       glob(os.path.join(mask_dir, "*.png")) + 
                       glob(os.path.join(mask_dir, "*.tif")))
    
    if len(image_paths) == 0:
        print(f"Warning: No images found in {image_dir}")
        print("Creating synthetic data for demonstration...")
        return create_synthetic_data(target_size)
    
    if len(image_paths) != len(mask_paths):
        print(f"Warning: Mismatch in number of images ({len(image_paths)}) and masks ({len(mask_paths)})")
    
    images = []
    masks = []
    
    # Process each image-mask pair
    for i, (img_path, mask_path) in enumerate(zip(image_paths, mask_paths)):
        # Load image
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Warning: Could not load image {img_path}")
            continue
            
        # Load mask
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"Warning: Could not load mask {mask_path}")
            continue
        
        # Resize images and masks
        image = cv2.resize(image, target_size)
        mask = cv2.resize(mask, target_size)
        
        # Normalize image to 0-1 range
        image = image.astype(np.float32) / 255.0
        
        # Normalize mask to binary 0/1
        mask = (mask > 127).astype(np.float32)
        
        images.append(image)
        masks.append(mask)
        
        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1} images...")
    
    # Convert to NumPy arrays and add channel dimension
    images = np.array(images)
    masks = np.array(masks)
    
    # Add channel dimension if not present
    if len(images.shape) == 3:
        images = np.expand_dims(images, axis=-1)
    if len(masks.shape) == 3:
        masks = np.expand_dims(masks, axis=-1)
    
    print(f"Loaded {len(images)} images with shape {images.shape}")
    print(f"Loaded {len(masks)} masks with shape {masks.shape}")
    
    return images, masks


def create_synthetic_data(target_size=(128, 128), num_samples=200):
    """
    Create synthetic brain MRI data for demonstration purposes.
    
    Args:
        target_size (tuple): Size of generated images
        num_samples (int): Number of samples to generate
    
    Returns:
        tuple: (images, masks) as NumPy arrays
    """
    print("Creating synthetic brain MRI data for demonstration...")
    
    images = []
    masks = []
    
    for i in range(num_samples):
        # Create synthetic brain-like image
        image = np.zeros(target_size, dtype=np.float32)
        
        # Add brain outline (ellipse)
        center = (target_size[1]//2, target_size[0]//2)
        axes = (target_size[1]//3, target_size[0]//3)
        cv2.ellipse(image, center, axes, 0, 0, 360, 0.7, -1)
        
        # Add some texture
        noise = np.random.normal(0, 0.1, target_size).astype(np.float32)
        image = np.clip(image + noise, 0, 1)
        
        # Create tumor mask
        mask = np.zeros(target_size, dtype=np.float32)
        
        # Add random tumor (circle)
        if np.random.random() > 0.3:  # 70% chance of tumor
            tumor_center = (
                np.random.randint(target_size[1]//4, 3*target_size[1]//4),
                np.random.randint(target_size[0]//4, 3*target_size[0]//4)
            )
            tumor_radius = np.random.randint(8, 20)
            cv2.circle(mask, tumor_center, tumor_radius, 1, -1)
        
        images.append(image)
        masks.append(mask)
    
    images = np.array(images)
    masks = np.array(masks)
    
    # Add channel dimension
    images = np.expand_dims(images, axis=-1)
    masks = np.expand_dims(masks, axis=-1)
    
    print(f"Generated {len(images)} synthetic images with shape {images.shape}")
    
    return images, masks


def build_unet_model(input_size=(128, 128, 1)):
    """
    Build U-Net model architecture for image segmentation.
    
    Args:
        input_size (tuple): Input image dimensions (height, width, channels)
    
    Returns:
        keras.Model: Compiled U-Net model
    """
    print("Building U-Net model...")
    
    inputs = keras.Input(shape=input_size)
    
    # Encoder (Contracting Path)
    # Block 1
    conv1 = layers.Conv2D(64, 3, activation='relu', padding='same')(inputs)
    conv1 = layers.Conv2D(64, 3, activation='relu', padding='same')(conv1)
    pool1 = layers.MaxPooling2D(pool_size=(2, 2))(conv1)
    
    # Block 2
    conv2 = layers.Conv2D(128, 3, activation='relu', padding='same')(pool1)
    conv2 = layers.Conv2D(128, 3, activation='relu', padding='same')(conv2)
    pool2 = layers.MaxPooling2D(pool_size=(2, 2))(conv2)
    
    # Block 3
    conv3 = layers.Conv2D(256, 3, activation='relu', padding='same')(pool2)
    conv3 = layers.Conv2D(256, 3, activation='relu', padding='same')(conv3)
    pool3 = layers.MaxPooling2D(pool_size=(2, 2))(conv3)
    
    # Block 4
    conv4 = layers.Conv2D(512, 3, activation='relu', padding='same')(pool3)
    conv4 = layers.Conv2D(512, 3, activation='relu', padding='same')(conv4)
    drop4 = layers.Dropout(0.5)(conv4)
    pool4 = layers.MaxPooling2D(pool_size=(2, 2))(drop4)
    
    # Bottleneck
    conv5 = layers.Conv2D(1024, 3, activation='relu', padding='same')(pool4)
    conv5 = layers.Conv2D(1024, 3, activation='relu', padding='same')(conv5)
    drop5 = layers.Dropout(0.5)(conv5)
    
    # Decoder (Expansive Path)
    # Block 6
    up6 = layers.Conv2D(512, 2, activation='relu', padding='same')(
        layers.UpSampling2D(size=(2, 2))(drop5))
    merge6 = layers.concatenate([drop4, up6], axis=3)
    conv6 = layers.Conv2D(512, 3, activation='relu', padding='same')(merge6)
    conv6 = layers.Conv2D(512, 3, activation='relu', padding='same')(conv6)
    
    # Block 7
    up7 = layers.Conv2D(256, 2, activation='relu', padding='same')(
        layers.UpSampling2D(size=(2, 2))(conv6))
    merge7 = layers.concatenate([conv3, up7], axis=3)
    conv7 = layers.Conv2D(256, 3, activation='relu', padding='same')(merge7)
    conv7 = layers.Conv2D(256, 3, activation='relu', padding='same')(conv7)
    
    # Block 8
    up8 = layers.Conv2D(128, 2, activation='relu', padding='same')(
        layers.UpSampling2D(size=(2, 2))(conv7))
    merge8 = layers.concatenate([conv2, up8], axis=3)
    conv8 = layers.Conv2D(128, 3, activation='relu', padding='same')(merge8)
    conv8 = layers.Conv2D(128, 3, activation='relu', padding='same')(conv8)
    
    # Block 9
    up9 = layers.Conv2D(64, 2, activation='relu', padding='same')(
        layers.UpSampling2D(size=(2, 2))(conv8))
    merge9 = layers.concatenate([conv1, up9], axis=3)
    conv9 = layers.Conv2D(64, 3, activation='relu', padding='same')(merge9)
    conv9 = layers.Conv2D(64, 3, activation='relu', padding='same')(conv9)
    
    # Output layer
    outputs = layers.Conv2D(1, 1, activation='sigmoid')(conv9)
    
    # Create model
    model = keras.Model(inputs=inputs, outputs=outputs)
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss=binary_crossentropy,
        metrics=[MeanIoU(num_classes=2)]
    )
    
    print("U-Net model built successfully!")
    print(f"Model parameters: {model.count_params():,}")
    
    return model


def train_model(model, X_train, y_train, X_val, y_val, epochs=25):
    """
    Train the U-Net model.
    
    Args:
        model: Compiled Keras model
        X_train: Training images
        y_train: Training masks
        X_val: Validation images
        y_val: Validation masks
        epochs (int): Number of training epochs
    
    Returns:
        keras.callbacks.History: Training history
    """
    print(f"Training model for {epochs} epochs...")
    
    # Define callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            'unet_brain_tumor_best.h5',
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
    ]
    
    # Train the model
    history = model.fit(
        X_train, y_train,
        batch_size=16,
        epochs=epochs,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save_weights('unet_brain_tumor.h5')
    print("Model training completed and weights saved to 'unet_brain_tumor.h5'")
    
    return history


def visualize_prediction(model, image, true_mask, title_suffix=""):
    """
    Visualize model prediction alongside original image and true mask.
    
    Args:
        model: Trained Keras model
        image: Input image (single sample)
        true_mask: Ground truth mask (single sample)
        title_suffix (str): Additional text for plot title
    """
    # Make prediction
    if len(image.shape) == 3:
        image_input = np.expand_dims(image, axis=0)
    else:
        image_input = image
    
    predicted_mask = model.predict(image_input, verbose=0)[0]
    
    # Convert to binary mask
    predicted_mask_binary = (predicted_mask > 0.5).astype(np.float32)
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    if len(image.shape) == 4:
        display_image = image[0, :, :, 0]
    elif len(image.shape) == 3:
        display_image = image[:, :, 0]
    else:
        display_image = image
    
    axes[0].imshow(display_image, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # True mask
    if len(true_mask.shape) == 4:
        display_true_mask = true_mask[0, :, :, 0]
    elif len(true_mask.shape) == 3:
        display_true_mask = true_mask[:, :, 0]
    else:
        display_true_mask = true_mask
    
    axes[1].imshow(display_true_mask, cmap='gray')
    axes[1].set_title('True Mask')
    axes[1].axis('off')
    
    # Predicted mask
    axes[2].imshow(predicted_mask_binary[:, :, 0], cmap='gray')
    axes[2].set_title('Predicted Mask')
    axes[2].axis('off')
    
    plt.suptitle(f'Brain Tumor Segmentation Results {title_suffix}')
    plt.tight_layout()
    plt.show()
    
    # Calculate IoU
    intersection = np.sum(display_true_mask * predicted_mask_binary[:, :, 0])
    union = np.sum(display_true_mask) + np.sum(predicted_mask_binary[:, :, 0]) - intersection
    iou = intersection / (union + 1e-8)
    print(f"IoU Score: {iou:.4f}")


def main_pipeline():
    """
    Main pipeline function that orchestrates the entire brain tumor segmentation workflow.
    """
    print("=" * 60)
    print("BRAIN TUMOR SEGMENTATION PIPELINE")
    print("=" * 60)
    
    # Define data directories
    # Note: These directories should contain your actual MRI images and masks
    image_dir = "data/images"  # Directory containing MRI images
    mask_dir = "data/masks"    # Directory containing segmentation masks
    
    # Step 1: Load and preprocess data
    images, masks = load_and_preprocess_data(image_dir, mask_dir, target_size=(128, 128))
    
    # Step 2: Split data into training and validation sets
    print("\nSplitting data into training and validation sets...")
    X_train, X_val, y_train, y_val = train_test_split(
        images, masks, 
        test_size=0.2, 
        random_state=42,
        stratify=None
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    
    # Step 3: Build U-Net model
    model = build_unet_model(input_size=(128, 128, 1))
    
    # Print model summary
    print("\nModel Architecture:")
    model.summary()
    
    # Step 4: Train the model
    history = train_model(model, X_train, y_train, X_val, y_val, epochs=25)
    
    # Plot training history
    print("\nPlotting training history...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss plot
    ax1.plot(history.history['loss'], label='Training Loss')
    ax1.plot(history.history['val_loss'], label='Validation Loss')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # IoU plot
    ax2.plot(history.history['mean_io_u'], label='Training IoU')
    ax2.plot(history.history['val_mean_io_u'], label='Validation IoU')
    ax2.set_title('Model IoU')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('IoU')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()
    
    # Step 5: Visualize predictions on validation samples
    print("\nVisualizing predictions on validation samples...")
    
    # Show predictions for first few validation samples
    num_samples_to_show = min(3, len(X_val))
    for i in range(num_samples_to_show):
        print(f"\nSample {i+1}:")
        visualize_prediction(
            model, 
            X_val[i:i+1], 
            y_val[i:i+1], 
            title_suffix=f"(Validation Sample {i+1})"
        )
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"Model saved as: unet_brain_tumor.h5")
    print(f"Best model saved as: unet_brain_tumor_best.h5")


if __name__ == "__main__":
    # Execute the complete pipeline
    main_pipeline()