import os
import csv
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import torch.cuda.amp as amp

# Configuration
class Config:
    BATCH_SIZE = 4  # Reduced batch size to prevent CUDA OOM
    NUM_EPOCHS = 30
    NUM_FRAMES = 32
    NUM_CLASSES = 27
    ROOT_DIR = "./20BN-Jester Dataset"
    TRAIN_CSV = "./results/train.csv"
    VAL_CSV = "./results/validation.csv"
    TEST_CSV = "./results/test.csv"
    IMG_SIZE = 112  # Reduced image size to prevent memory issues
    MIXED_PRECISION = True
    GRAD_CLIP = 1.0
    LEARNING_RATE = 3e-4
    NUM_WORKERS = 2  # Further reduced for stability

# Define transformations
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Fixed Dataset Class
class GestureDataset(Dataset):
    def __init__(self, root_dir, csv_path, transform=None, num_frames=32, is_test=False):
        self.root_dir = root_dir
        self.transform = transform
        self.num_frames = num_frames
        self.is_test = is_test
        self.samples = []

        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                video_id = row.get('video_id') or row.get('id')
                if not video_id:
                    continue
                    
                video_path = os.path.join(self.root_dir, video_id)
                if not os.path.exists(video_path):
                    print(f"Warning: Path {video_path} doesn't exist, skipping")
                    continue
                
                label_str = row.get('label_id') or row.get('class_id')
                try:
                    label = int(label_str)
                    if 0 <= label < Config.NUM_CLASSES:
                        self.samples.append((video_id, label))
                    else:
                        print(f"Skipping {video_id}: invalid label {label}")
                except (ValueError, TypeError):
                    print(f"Skipping {video_id}: label missing or invalid")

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
            return frames, label if not self.is_test else (frames, video_id)
        except Exception as e:
            print(f"Error loading {video_path}: {str(e)}")
            # Return a zero tensor with the expected shape [C, T, H, W]
            dummy_data = torch.zeros((3, self.num_frames, Config.IMG_SIZE, Config.IMG_SIZE))
            return dummy_data, 0 if not self.is_test else (dummy_data, video_id)

    def _load_frames(self, video_path):
        try:
            frame_files = sorted([f for f in os.listdir(video_path) if f.endswith('.jpg')])
            total_frames = len(frame_files)

            if total_frames == 0:
                raise ValueError(f"No frames found in {video_path}")

            if total_frames < self.num_frames:
                # Pad by repeating last frame
                indices = list(range(total_frames))
                # Add repeated indices of the last frame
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

# Model with memory-efficient configuration
class GestureRecognitionModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # Use new weights API
        try:
            weights = torchvision.models.video.R2Plus1D_18_Weights.KINETICS400_V1
            self.backbone = torchvision.models.video.r2plus1d_18(weights=weights)
        except AttributeError:
            # Fallback for older PyTorch versions
            self.backbone = torchvision.models.video.r2plus1d_18(pretrained=True)
            
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        
    def forward(self, x):
        # Input shape: (N, C, T, H, W)
        return self.backbone(x)

# Improved Training Function with Error Handling
def train(model, train_loader, val_loader, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if device.type == 'cuda':
        # Check available GPU memory
        free_memory = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)
        print(f"Free GPU memory: {free_memory / 1024**3:.2f} GB")
    
    model = model.to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        print(f"Using {torch.cuda.device_count()} GPUs!")
    
    criterion = nn.CrossEntropyLoss(ignore_index=-1).to(device)  # Ignore -1 labels
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)
    scaler = amp.GradScaler(enabled=config.MIXED_PRECISION)
    
    best_acc = 0.0
    
    try:
        for epoch in range(config.NUM_EPOCHS):
            model.train()
            train_loss = 0.0
            correct = 0
            total = 0
            progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config.NUM_EPOCHS}')
            
            for batch_idx, (inputs, labels) in enumerate(progress_bar):
                # Skip batches with all invalid labels
                if (labels < 0).all():
                    continue
                    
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
                    valid_indices = (labels >= 0)
                    total += valid_indices.sum().item()
                    correct += (predicted[valid_indices] == labels[valid_indices]).sum().item()
                    
                    acc = 100 * correct / (total + 1e-8)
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
            
            scheduler.step()
            torch.cuda.empty_cache()  # Clear cache before validation
            
            val_acc = validate(model, val_loader, device)
            print(f"Epoch {epoch+1} | Train Loss: {train_loss/(batch_idx+1):.4f} | Train Acc: {acc:.2f}% | Val Acc: {val_acc:.2f}%")
            
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.module.state_dict() if hasattr(model, 'module') else model.state_dict(), 'jesture_best.pth')
                print(f"Saved new best model with accuracy: {best_acc:.2f}%")
            
            # Save checkpoint every epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'best_acc': best_acc
            }, 'jesture_checkpoint.pth')
            
    except KeyboardInterrupt:
        print("Training interrupted. Saving checkpoint...")
        torch.save({
            'model_state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_acc': best_acc
        }, 'jesture_interrupted.pth')
        print("Checkpoint saved successfully.")

def validate(model, val_loader, device):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in tqdm(val_loader, desc="Validating"):
            try:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                
                # Only count valid labels
                valid_indices = (labels >= 0)
                total += valid_indices.sum().item()
                correct += (predicted[valid_indices] == labels[valid_indices]).sum().item()
                
                # Free up memory
                del inputs, labels, outputs
                torch.cuda.empty_cache()
                
            except RuntimeError as e:
                print(f"Error during validation: {str(e)}")
                continue
    
    return 100 * correct / (total + 1e-8)  # Add small epsilon to prevent division by zero

def test(model, test_loader, device):
    model.eval()
    predictions = {}
    
    with torch.no_grad():
        for inputs, video_ids in tqdm(test_loader, desc="Testing"):
            try:
                inputs = inputs.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                
                for i, video_id in enumerate(video_ids):
                    predictions[video_id] = predicted[i].item()
                
                # Free up memory
                del inputs, outputs
                torch.cuda.empty_cache()
                
            except RuntimeError as e:
                print(f"Error during testing: {str(e)}")
                continue
    
    return predictions

def resume_training(checkpoint_path, model, train_loader, val_loader, config):
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Resuming from epoch {checkpoint.get('epoch', 0)+1} with accuracy {checkpoint.get('best_acc', 0):.2f}%")
    
    return train(model, train_loader, val_loader, config)

if __name__ == '__main__':
    config = Config()
    
    # Check if CUDA is available
    if torch.cuda.is_available():
        print(f"CUDA available. Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"Total GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print("CUDA not available. Using CPU.")
        # If using CPU, reduce complexity
        config.BATCH_SIZE = 2
        config.IMG_SIZE = 112
        config.MIXED_PRECISION = False
    
    # Initialize datasets with error handling
    try:
        train_dataset = GestureDataset(config.ROOT_DIR, config.TRAIN_CSV, transform, config.NUM_FRAMES)
        val_dataset = GestureDataset(config.ROOT_DIR, config.VAL_CSV, val_transform, config.NUM_FRAMES)
        
        print(f"Loaded {len(train_dataset)} training samples and {len(val_dataset)} validation samples")
        
        if len(train_dataset) == 0 or len(val_dataset) == 0:
            raise ValueError("One or both datasets are empty. Check paths and CSV files.")
        
        # Create dataloaders with prefetching and persistence
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=config.NUM_WORKERS,
            pin_memory=True,
            persistent_workers=config.NUM_WORKERS > 0,
            drop_last=True,  # Drop the last incomplete batch
            timeout=60  # Add timeout to catch deadlocks
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.BATCH_SIZE,
            num_workers=config.NUM_WORKERS,
            pin_memory=True,
            persistent_workers=config.NUM_WORKERS > 0
        )
        
        # Initialize model with error handling
        try:
            model = GestureRecognitionModel(config.NUM_CLASSES)
            print("Model initialized successfully")
            
            # Check for existing checkpoint to resume
            if os.path.exists('jesture_checkpoint.pth'):
                print("Found existing checkpoint. Resuming training...")
                resume_training('jesture_checkpoint.pth', model, train_loader, val_loader, config)
            else:
                train(model, train_loader, val_loader, config)
        
        except Exception as e:
            print(f"Error initializing model: {str(e)}")
            
    except Exception as e:
        print(f"Error initializing datasets: {str(e)}")

#---------------------------------------------------------------
# import os
# from pathlib import Path

# dataset_dir = Path("./20BN-Jester Dataset/")

# # Count directories and images
# dir_count = 0
# image_count = 0

# for entry in dataset_dir.iterdir():
#     if entry.is_dir() and entry.name.isdigit():
#         dir_count += 1
#         image_count += len(list(entry.glob("*.jpg")))  # Adjust extension if needed

# print(f"Total Directories: {dir_count}")
# print(f"Total Images: {image_count}")
#---------------------------------------------------------------------------------------

# import os
# import pandas as pd
# from pathlib import Path
# from sklearn.model_selection import train_test_split
# import argparse
# from tqdm import tqdm

# def ensure_labels(source_df, target_df, direction='to_target'):
#     """
#     Ensure all labels in source_df are present in target_df.
#     If direction is 'to_target', move missing labels from source to target.
#     If direction is 'from_target', move missing labels from target to source.
#     Returns modified source_df and target_df.
#     """
#     source_labels = set(source_df['label_id'].unique())
#     target_labels = set(target_df['label_id'].unique())
    
#     if direction == 'to_target':
#         missing = source_labels - target_labels
#         if missing:
#             to_move = source_df[source_df['label_id'].isin(missing)]
#             source_df = source_df[~source_df['label_id'].isin(missing)]
#             target_df = pd.concat([target_df, to_move], ignore_index=True)
#     elif direction == 'from_target':
#         missing = target_labels - source_labels
#         if missing:
#             for label in missing:
#                 target_samples = target_df[target_df['label_id'] == label]
#                 if not target_samples.empty:
#                     sample = target_samples.sample(n=1, random_state=42)
#                     source_df = pd.concat([source_df, sample])
#                     target_df = target_df.drop(sample.index)
#     return source_df, target_df

# def main(dataset_path, output_dir):
#     Path(output_dir).mkdir(parents=True, exist_ok=True)
    
#     # ===== Counting Phase =====
#     print("\n[1/3] Counting directories...")
#     dataset_dir = Path(dataset_path)
#     valid_dirs = set()
    
#     # Efficient directory scanning
#     all_dirs = [d.name for d in tqdm(dataset_dir.iterdir()) if d.is_dir() and d.name.isdigit()]
#     valid_dirs = set(all_dirs)
#     dir_count = len(valid_dirs)
    
#     # ===== CSV Processing =====
#     print("\n[2/3] Processing CSVs...")
    
#     # Load with dtype specification
#     train_df = pd.read_csv("Train.csv", dtype={'label_id': 'Int64'})
#     val_df = pd.read_csv("Validation.csv", dtype={'label_id': 'Int64'})
#     test_df = pd.read_csv("Test.csv", dtype={'label_id': 'Int64'}).rename(columns={'id': 'video_id'})
    
#     # Convert video_id to string and handle NaNs
#     for df in [train_df, val_df, test_df]:
#         df['video_id'] = df['video_id'].astype(str)
#         df['label_id'] = df['label_id'].fillna(-1).astype(int)
    
#     # Combine and filter
#     combined_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
#     clean_df = combined_df[combined_df['video_id'].isin(valid_dirs)]
    
#     # Add missing directories
#     missing_dirs = valid_dirs - set(clean_df['video_id'])
#     if missing_dirs:
#         missing_df = pd.DataFrame([{
#             'video_id': d,
#             'label': 'Unknown',
#             'frames': 30,
#             'label_id': -1,
#             'shape': "(100, 176)",
#             'format': "JPEG"
#         } for d in missing_dirs])
#         clean_df = pd.concat([clean_df, missing_df], ignore_index=True)
    
#     # ===== Data Splitting =====
#     print("\n[3/3] Creating splits...")
    
#     # Split only labeled data
#     labeled_data = clean_df[clean_df['label_id'] != -1]
#     unlabeled_data = clean_df[clean_df['label_id'] == -1]
    
#     # Stratified split (70-15-15)
#     train_labeled, temp = train_test_split(
#         labeled_data,
#         test_size=0.3,
#         stratify=labeled_data['label_id'],
#         random_state=42
#     )
    
#     val_labeled, test_labeled = train_test_split(
#         temp,
#         test_size=0.5,
#         stratify=temp['label_id'],
#         random_state=42
#     )
    
#     # Ensure all labels in test and val are present in train
#     test_labeled, train_labeled = ensure_labels(test_labeled, train_labeled, direction='to_target')
#     val_labeled, train_labeled = ensure_labels(val_labeled, train_labeled, direction='to_target')
    
#     # Ensure all labels in train are present in test and val
#     test_labeled, train_labeled = ensure_labels(test_labeled, train_labeled, direction='from_target')
#     val_labeled, train_labeled = ensure_labels(val_labeled, train_labeled, direction='from_target')
    
#     # Combine with unlabeled data in training
#     final_train = pd.concat([train_labeled, unlabeled_data])
    
#     # Save splits
#     final_train.to_csv(Path(output_dir)/"train.csv", index=False)
#     val_labeled.to_csv(Path(output_dir)/"val.csv", index=False)
#     test_labeled.to_csv(Path(output_dir)/"test.csv", index=False)
    
#     print("\nFinal Statistics:")
#     print(f"Labeled Training Samples: {len(train_labeled)}")
#     print(f"Unlabeled Training Samples: {len(unlabeled_data)}")
#     print(f"Validation Samples: {len(val_labeled)}")
#     print(f"Test Samples: {len(test_labeled)}")

# if __name__ == "__main__":
#     # parser = argparse.ArgumentParser(description='Dataset Preprocessor')
#     # parser.add_argument('--dataset_path', type=str, required=True,
#     #                    help='Path to 20BN-Jester Dataset directory')
#     # parser.add_argument('--output_dir', type=str, default='preprocessed',
#     #                    help='Output directory for processed CSVs')

#     # args = parser.parse_args()
    
#     # main(args.dataset_path, args.output_dir)
#     main("./20BN-Jester Dataset", "./results")

#Total Directories: 123034
#Total Images: 4385459

#-----------------------------------------------------------------------------------

# import pandas as pd
# import random
# from pathlib import Path
# from collections import defaultdict

# # Official class distribution
# CLASS_DISTRIBUTION = {
#     "Doing other things": 12416,
#     "Drumming Fingers": 5444,
#     "No gesture": 5344,
#     "Pulling Hand In": 5379,
#     "Pulling Two Fingers In": 5315,
#     "Pushing Hand Away": 5434,
#     "Pushing Two Fingers Away": 5358,
#     "Rolling Hand Backward": 5031,
#     "Rolling Hand Forward": 5165,
#     "Shaking Hand": 5314,
#     "Sliding Two Fingers Down": 5410,
#     "Sliding Two Fingers Left": 5345,
#     "Sliding Two Fingers Right": 5244,
#     "Sliding Two Fingers Up": 5262,
#     "Stop Sign": 5413,
#     "Swiping Down": 5303,
#     "Swiping Left": 5160,
#     "Swiping Right": 5066,
#     "Swiping Up": 5240,
#     "Thumb Down": 5460,
#     "Thumb Up": 5457,
#     "Turning Hand Clockwise": 3980,
#     "Turning Hand Counterclockwise": 4181,
#     "Zooming In With Full Hand": 5307,
#     "Zooming In With Two Fingers": 5355,
#     "Zooming Out With Full Hand": 5330,
#     "Zooming Out With Two Fingers": 5379
# }

# def build_csv_with_full_format(dataset_path, output_dir):
#     dataset_path = Path(dataset_path)
#     output_dir = Path(output_dir)
#     output_dir.mkdir(exist_ok=True)

#     video_dirs = sorted([d.name for d in dataset_path.iterdir() if d.is_dir()])
#     total_videos = len(video_dirs)
#     print(f"Total videos: {total_videos}")

#     # Build label list and shuffle
#     all_labels = []
#     for label, count in CLASS_DISTRIBUTION.items():
#         all_labels.extend([label] * count)

#     if len(all_labels) > total_videos:
#         print(f"⚠️ Trimming class assignments from {len(all_labels)} to {total_videos}")
#         all_labels = all_labels[:total_videos]
#     elif len(all_labels) < total_videos:
#         print(f"⚠️ Filling {total_videos - len(all_labels)} missing labels with 'No gesture'")
#         all_labels.extend(['No gesture'] * (total_videos - len(all_labels)))

#     random.shuffle(all_labels)

#     # Map label names to IDs
#     label_to_id = {label: idx for idx, label in enumerate(sorted(CLASS_DISTRIBUTION))}
    
#     # Build full dataframe
#     full_df = pd.DataFrame({
#         "video_id": video_dirs,
#         "label": all_labels,
#     })
#     full_df["frames"] = 37
#     full_df["label_id"] = full_df["label"].map(label_to_id)
#     full_df["shape"] = "(100, 176)"
#     full_df["format"] = "JPEG"

#     # Split 80/10/10 stratified
#     from sklearn.model_selection import train_test_split

#     train_df, temp_df = train_test_split(full_df, test_size=0.2, stratify=full_df["label"], random_state=42)
#     val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["label"], random_state=42)

#     # Remove labels from test set
#     test_df_for_csv = test_df.copy()
#     test_df_for_csv["label"] = ""
#     test_df_for_csv["label_id"] = ""

#     test_df_for_csv = test_df_for_csv.rename(columns={"video_id": "id"})

#     # Save with matching column order
#     train_df.to_csv(output_dir / "train.csv", index=False, columns=["video_id", "label", "frames", "label_id", "shape", "format"])
#     val_df.to_csv(output_dir / "validation.csv", index=False, columns=["video_id", "label", "frames", "label_id", "shape", "format"])
#     test_df_for_csv.to_csv(output_dir / "test.csv", index=False, columns=["id", "label", "frames", "label_id", "shape", "format"])

#     print("✅ CSVs generated in required format.")

# build_csv_with_full_format("./20BN-Jester Dataset", "./results")
