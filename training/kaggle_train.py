# Kaggle Notebook for 20BN-Jester Dataset Gesture Recognition
import os
import zipfile
import shutil
import csv
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm.notebook import tqdm
import torch.cuda.amp as amp
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Configuration
class Config:
    # Dataset settings
    DATASET_ZIP = "../input/20bn-jester/20bn-jester-v1.zip"  # Update this path to your ZIP file
    LABEL_CSV = "../input/20bn-jester-dataset/jester-v1-all_data.csv"  # Path to the labels CSV
    TRAIN_CSV = "../input/20bn-jester-dataset/jester-v1-train.csv"   # Path to train CSV
    VAL_CSV = "../input/20bn-jester-dataset/jester-v1-validation.csv"  # Path to validation CSV
    TEST_CSV = "../input/20bn-jester-dataset/jester-v1-test.csv"     # Path to test CSV
    EXTRACT_DIR = "./jester_dataset"  # Where to extract the dataset
    
    # Training settings
    BATCH_SIZE = 8
    NUM_EPOCHS = 15
    NUM_FRAMES = 16  # Reduced from 32 for faster training
    IMG_SIZE = 112   # R(2+1)D recommended size
    LEARNING_RATE = 3e-4
    
    # Hardware settings
    MIXED_PRECISION = True  # Use mixed precision for faster training
    GRAD_CLIP = 1.0
    NUM_WORKERS = 2
    
    # Model settings
    NUM_CLASSES = 27  # 27 gesture classes in Jester dataset
    
    # Checkpointing
    CHECKPOINT_DIR = "./checkpoints"
    BEST_MODEL_PATH = "jester_best_model.pth"
    CHECKPOINT_PATH = "jester_checkpoint.pth"
    
    # Inference settings
    SAVE_ONNX = True  # Save ONNX model for deployment
    ONNX_PATH = "jester_model.onnx"


# Helper functions for dataset preparation
def prepare_dataset():
    """Extract dataset if needed and set up directory structure"""
    config = Config()
    
    # Create checkpoint directory
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    
    # Check if extraction is needed
    if not os.path.exists(config.EXTRACT_DIR):
        print(f"Creating extraction directory {config.EXTRACT_DIR}")
        os.makedirs(config.EXTRACT_DIR, exist_ok=True)
        
        # Extract only if needed (can be very time consuming)
        if not os.listdir(config.EXTRACT_DIR):
            print("Extracting dataset. This may take a while...")
            
            # Option 1: Extract a subset for faster experimentation
            with zipfile.ZipFile(config.DATASET_ZIP, 'r') as zip_ref:
                # Get list of all files in the zip
                all_files = zip_ref.namelist()
                
                # Filter to only extract first 1000 samples for quick testing
                # Comment this section for full dataset extraction
                sample_folders = set()
                for file in all_files:
                    folder = file.split('/')[0] if '/' in file else ''
                    if folder and folder not in sample_folders and len(sample_folders) < 1000:
                        sample_folders.add(folder)
                
                # Extract only files from the selected folders
                for file in tqdm(all_files, desc="Extracting sample dataset"):
                    folder = file.split('/')[0] if '/' in file else ''
                    if folder in sample_folders:
                        zip_ref.extract(file, config.EXTRACT_DIR)
            
            print("Sample dataset extracted!")
            
            # Option 2: For full dataset extraction (uncomment if needed)
            # This will take a long time and might time out on Kaggle
            # with zipfile.ZipFile(config.DATASET_ZIP, 'r') as zip_ref:
            #    zip_ref.extractall(config.EXTRACT_DIR)
            # print("Full dataset extracted!")
    else:
        print(f"Dataset directory {config.EXTRACT_DIR} already exists")
    
    # Load and process label mapping
    label_map = {}
    class_names = []
    
    try:
        with open(config.LABEL_CSV, 'r') as f:
            for i, line in enumerate(f):
                label = line.strip()
                label_map[i] = label
                class_names.append(label)
        print(f"Loaded {len(label_map)} class labels")
    except FileNotFoundError:
        print(f"Warning: Labels file {config.LABEL_CSV} not found")
        # Create dummy labels if file not found
        for i in range(config.NUM_CLASSES):
            label_map[i] = f"Class {i}"
            class_names.append(f"Class {i}")
    
    return class_names


# Data augmentation and transforms
def get_transforms(is_train=True):
    """Get the appropriate transforms for training or validation"""
    if is_train:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


# Dataset class
class GestureDataset(Dataset):
    def __init__(self, root_dir, csv_path, transform=None, num_frames=16, is_test=False):
        self.root_dir = root_dir
        self.transform = transform
        self.num_frames = num_frames
        self.is_test = is_test
        self.samples = []
        
        try:
            if csv_path.endswith('.csv'):
                with open(csv_path, 'r') as f:
                    reader = csv.reader(f)
                    for row in reader:
                        if not row:
                            continue
                            
                        # Handle different CSV formats
                        if len(row) == 1:  # Just video ID for test set
                            video_id, label = row[0], -1
                        elif len(row) == 2:  # Video ID and class ID
                            video_id, label = row[0], int(row[1])
                        else:
                            continue
                        
                        # Check if the video folder exists
                        video_path = os.path.join(self.root_dir, video_id)
                        if not os.path.exists(video_path):
                            continue
                        
                        self.samples.append((video_id, label))
            else:
                # Fallback: Use all subdirectories as samples
                for video_id in os.listdir(root_dir):
                    video_path = os.path.join(root_dir, video_id)
                    if os.path.isdir(video_path):
                        self.samples.append((video_id, 0))  # Assign dummy label 0
                        
            print(f"Loaded {len(self.samples)} samples from {csv_path}")
        
        except Exception as e:
            print(f"Error loading dataset: {str(e)}")
            # Fallback: scan directories
            for video_id in os.listdir(root_dir):
                video_path = os.path.join(root_dir, video_id)
                if os.path.isdir(video_path):
                    self.samples.append((video_id, 0))  # Assign dummy label 0
                    
            print(f"Fallback: Loaded {len(self.samples)} samples by scanning directories")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_id, label = self.samples[idx]
        video_path = os.path.join(self.root_dir, video_id)
        
        try:
            frames = self._load_frames(video_path)
            if self.transform:
                transformed_frames = []
                for frame in frames:
                    transformed_frame = self.transform(frame)
                    transformed_frames.append(transformed_frame)
                frames = torch.stack(transformed_frames)  # Stack to [T, C, H, W]
                frames = frames.permute(1, 0, 2, 3)  # Change to [C, T, H, W] for R(2+1)D
            
            if self.is_test:
                return frames, video_id
            else:
                return frames, label
        except Exception as e:
            print(f"Error loading {video_path}: {str(e)}")
            # Return a zero tensor with the expected shape [C, T, H, W]
            dummy_data = torch.zeros((3, self.num_frames, Config.IMG_SIZE, Config.IMG_SIZE))
            if self.is_test:
                return dummy_data, video_id
            else:
                return dummy_data, 0  # Use label 0 as fallback

    def _load_frames(self, video_path):
        try:
            frame_files = sorted([f for f in os.listdir(video_path) if f.endswith('.jpg')])
            total_frames = len(frame_files)

            if total_frames == 0:
                raise ValueError(f"No frames found in {video_path}")

            if total_frames < self.num_frames:
                # Pad by repeating last frame
                indices = list(range(total_frames))
                indices += [total_frames - 1] * (self.num_frames - total_frames)
            else:
                # Sample evenly spaced frames
                indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)

            frames = []
            for i in indices:
                frame_path = os.path.join(video_path, frame_files[i])
                frame = cv2.imread(frame_path)
                if frame is None:
                    raise ValueError(f"Failed to read frame: {frame_path}")
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
                
            return frames
        except Exception as e:
            print(f"Error in _load_frames for {video_path}: {str(e)}")
            raise


# Model definition
class GestureRecognitionModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        try:
            # Try the newer PyTorch API
            weights = torchvision.models.video.R2Plus1D_18_Weights.KINETICS400_V1
            self.backbone = torchvision.models.video.r2plus1d_18(weights=weights)
        except (AttributeError, ImportError):
            # Fallback for older PyTorch versions
            self.backbone = torchvision.models.video.r2plus1d_18(pretrained=True)
            
        # Replace the final classification layer
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        
    def forward(self, x):
        return self.backbone(x)
    
    def export_onnx(self, path, device):
        """Export model to ONNX format for inference"""
        self.eval()
        dummy_input = torch.randn(1, 3, Config.NUM_FRAMES, Config.IMG_SIZE, Config.IMG_SIZE, device=device)
        input_names = ["input"]
        output_names = ["output"]
        
        torch.onnx.export(
            self, 
            dummy_input, 
            path, 
            verbose=True, 
            input_names=input_names, 
            output_names=output_names,
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            },
            opset_version=12
        )
        print(f"Model exported to ONNX format at {path}")


# Training and validation functions
def train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, epoch, config):
    model.train()
    train_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config.NUM_EPOCHS}')
    
    for batch_idx, (inputs, labels) in enumerate(progress_bar):
        try:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            with amp.autocast(enabled=config.MIXED_PRECISION):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            # Skip backprop if loss is invalid
            if not torch.isfinite(loss):
                print(f"Warning: Non-finite loss detected: {loss.item()}. Skipping batch.")
                continue
            
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            
            # Calculate batch accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            acc = 100 * correct / total
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{acc:.2f}%"})
            
            # Free up memory
            del inputs, labels, outputs, loss
            torch.cuda.empty_cache()
            
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                print(f"CUDA OOM in batch {batch_idx}. Skipping this batch.")
                torch.cuda.empty_cache()
            else:
                print(f"Runtime error in batch {batch_idx}: {str(e)}")
                if "cuDNN" in str(e):
                    print("Trying to recover from cuDNN error...")
                    torch.cuda.empty_cache()
                else:
                    raise
    
    return train_loss / (batch_idx + 1), acc


def validate(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(tqdm(val_loader, desc="Validating")):
            try:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                with amp.autocast(enabled=Config.MIXED_PRECISION):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # Save predictions and targets for confusion matrix
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(labels.cpu().numpy())
                
                # Free up memory
                del inputs, labels, outputs, loss
                torch.cuda.empty_cache()
                
            except RuntimeError as e:
                print(f"Error during validation: {str(e)}")
                continue
    
    val_acc = 100 * correct / total
    return val_loss / (batch_idx + 1), val_acc, all_preds, all_targets


# Training function with early stopping and checkpointing
def train_model(model, train_loader, val_loader, config, class_names):
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Print model summary
    print(f"Model: {model.__class__.__name__}")
    print(f"Training on {device}")
    
    # Initialize loss, optimizer and scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)
    scaler = amp.GradScaler(enabled=config.MIXED_PRECISION)
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    early_stop_counter = 0
    early_stop_patience = 5
    
    try:
        for epoch in range(config.NUM_EPOCHS):
            # Train one epoch
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, device, epoch, config
            )
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            
            # Validate
            val_loss, val_acc, all_preds, all_targets = validate(model, val_loader, criterion, device)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            # Step the learning rate scheduler
            scheduler.step()
            
            # Print epoch results
            print(f"Epoch {epoch+1}/{config.NUM_EPOCHS} | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            
            # Check if this is the best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                early_stop_counter = 0
                
                # Save best model
                torch.save(model.state_dict(), os.path.join(config.CHECKPOINT_DIR, config.BEST_MODEL_PATH))
                print(f"Saved best model with validation accuracy: {best_val_acc:.2f}%")
                
                # Generate confusion matrix for best model
                if epoch > 0:  # Skip the first epoch
                    cm = confusion_matrix(all_targets, all_preds)
                    plt.figure(figsize=(12, 10))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                               xticklabels=class_names, yticklabels=class_names)
                    plt.xlabel('Predicted')
                    plt.ylabel('True')
                    plt.title(f'Confusion Matrix - Epoch {epoch+1}')
                    plt.tight_layout()
                    plt.savefig(os.path.join(config.CHECKPOINT_DIR, f'confusion_matrix_epoch_{epoch+1}.png'))
                    plt.close()
            else:
                early_stop_counter += 1
            
            # Save checkpoint every epoch
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'best_val_acc': best_val_acc,
                'history': history
            }
            torch.save(checkpoint, os.path.join(config.CHECKPOINT_DIR, config.CHECKPOINT_PATH))
            
            # Check for early stopping
            if early_stop_counter >= early_stop_patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
                
    except KeyboardInterrupt:
        print("Training interrupted by user. Saving checkpoint...")
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'history': history,
            'best_val_acc': best_val_acc
        }, os.path.join(config.CHECKPOINT_DIR, 'jester_interrupted.pth'))
        print("Checkpoint saved successfully.")
    
    # Plot training history
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(config.CHECKPOINT_DIR, 'training_history.png'))
    plt.show()
    
    # Export to ONNX for inference
    if config.SAVE_ONNX:
        # Load best model for export
        model.load_state_dict(torch.load(os.path.join(config.CHECKPOINT_DIR, config.BEST_MODEL_PATH)))
        model.export_onnx(os.path.join(config.CHECKPOINT_DIR, config.ONNX_PATH), device)
    
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    return model, history


# Real-time inference utility functions
def preprocess_frame(frame, target_size=(112, 112)):
    """Preprocess a single frame for model inference"""
    # Resize
    frame = cv2.resize(frame, target_size)
    
    # Convert to RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Convert to float and normalize
    frame = frame.astype(np.float32) / 255.0
    frame = (frame - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    
    # Convert to torch tensor
    frame = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0)
    
    return frame


class GesturePredictor:
    """Class for real-time gesture prediction"""
    def __init__(self, model_path, class_names, device='cuda', num_frames=16):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = GestureRecognitionModel(len(class_names))
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        self.class_names = class_names
        self.num_frames = num_frames
        self.frame_buffer = []
        self.threshold = 0.7  # Confidence threshold
        
    def add_frame(self, frame):
        """Add a frame to the buffer"""
        if len(self.frame_buffer) >= self.num_frames:
            self.frame_buffer.pop(0)
        
        processed_frame = preprocess_frame(frame)
        self.frame_buffer.append(processed_frame)
    
    def predict(self):
        """Make prediction when enough frames are collected"""
        if len(self.frame_buffer) < self.num_frames:
            return None, 0.0
        
        # Stack frames and prepare input
        frames = torch.cat(self.frame_buffer, dim=1)  # Shape: [1, C*T, H, W]
        frames = frames.reshape(1, 3, self.num_frames, 112, 112).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(frames)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, prediction = torch.max(probabilities, dim=1)
            
            if confidence.item() > self.threshold:
                return self.class_names[prediction.item()], confidence.item()
            else:
                return "Uncertain", confidence.item()
            

# Main function
def main():
    # Prepare dataset
    class_names = prepare_dataset()
    config = Config()
    
    # Create transforms
    train_transform = get_transforms(is_train=True)
    val_transform = get_transforms(is_train=False)
    
    # Create datasets
    try:
        train_dataset = GestureDataset(
            config.EXTRACT_DIR, 
            config.TRAIN_CSV, 
            transform=train_transform, 
            num_frames=config.NUM_FRAMES
        )
        
        val_dataset = GestureDataset(
            config.EXTRACT_DIR, 
            config.VAL_CSV, 
            transform=val_transform, 
            num_frames=config.NUM_FRAMES
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=config.BATCH_SIZE, 
            shuffle=True, 
            num_workers=config.NUM_WORKERS,
            pin_memory=True,
            drop_last=True  # Prevent issues with smaller last batch
        )
        
        val_loader = DataLoader(
            val_dataset, 
            batch_size=config.BATCH_SIZE, 
            shuffle=False, 
            num_workers=config.NUM_WORKERS,
            pin_memory=True
        )
        
        # Create model
        model = GestureRecognitionModel(config.NUM_CLASSES)
        
        # Train the model
        model, history = train_model(model, train_loader, val_loader, config, class_names)
        
        print("Training completed successfully!")
        
        # Example of how to use the model for inference
        print("\nExample code for real-time inference:")
        print("""
        # Load trained model
        predictor = GesturePredictor(
            model_path='./checkpoints/jester_best_model.pth',
            class_names=class_names,
            device='cuda'  # or 'cpu' if no GPU available
        )
        
        # In a video capture loop:
        cap = cv2.VideoCapture(0)  # Open webcam
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Add frame to predictor buffer
            predictor.add_frame(frame)
            
            # Get prediction
            gesture, confidence = predictor.predict()
            
            # Display result on frame
            cv2.putText(frame, f"{gesture}: {confidence:.2f}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('Gesture Recognition', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows()
        """)
        
    except Exception as e:
        print(f"Error in main function: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()