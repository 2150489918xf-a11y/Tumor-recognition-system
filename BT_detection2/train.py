import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'
import cv2
import warnings
import timm
import torch
import copy
import types
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import albumentations as A
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from tqdm import tqdm
from PIL import Image
from collections import defaultdict
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

class BrainMRIDataset(Dataset):
    def __init__(self, df, transforms=None):
        self.df = df
        self.transforms = transforms
        self.labels = self.df['label'].map({'yes': 1, 'no': 0}).values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        filepath = self.df.loc[idx, 'filepath']
        label = self.labels[idx]
        image = cv2.imread(filepath)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transforms:
            transformed = self.transforms(image=image)
            image = transformed['image']

        return image, torch.tensor(label, dtype=torch.float32)

def create_model(num_classes=1):
    model = timm.create_model(model_name="tinynet_e.in1k", pretrained=True, num_classes=num_classes)

    return model

if __name__ == '__main__':
    sns.set_style("darkgrid")
    warnings.filterwarnings('ignore')
    DATA_DIR = './dataset'
    DATA_DIR2 = './dataset2'
    classes = [folder for folder in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, folder))]
    classes2 = [folder for folder in os.listdir(DATA_DIR2) if os.path.isdir(os.path.join(DATA_DIR2, folder))]
    # 查看数据信息

    data = []
    data2 = []
    for cls in classes:
        class_path = os.path.join(DATA_DIR, cls)
        for filename in os.listdir(class_path):
            filepath = os.path.join(class_path, filename)
            data.append({'filepath': filepath, 'label': cls})

    for cls in classes2:
        class_path = os.path.join(DATA_DIR2, cls)
        for filename in os.listdir(class_path):
            filepath = os.path.join(class_path, filename)
            data2.append({'filepath': filepath, 'label': cls})

    df = pd.DataFrame(data)
    df = df.sample(frac=1).reset_index(drop=True)

    df2 = pd.DataFrame(data2)
    df2 = df2.sample(frac=1).reset_index(drop=True)

    IMG_SIZE = 224
    BATCH_SIZE = 32
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=666)

    for train_index, val_index in splitter.split(df, df['label']):
        train_df = df.iloc[train_index]
        val_df = df.iloc[val_index]

    # 将新数据集添加到训练集
    train_df = pd.concat([train_df, df2], ignore_index=True)
    # print(val_df)

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    train_transforms = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=20, p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
        A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.5),
        A.CoarseDropout(max_holes=8, max_height=IMG_SIZE // 8, max_width=IMG_SIZE // 8,
                        min_holes=1, fill_value=0, p=0.5),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2()
    ])

    val_transforms = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2()
    ])
    PRETRAINED = True
    device = "cuda"
    model = create_model()
    model.to(device)
    train_dataset = BrainMRIDataset(train_df, transforms=train_transforms)
    val_dataset = BrainMRIDataset(val_df, transforms=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # train_dataset2 = BrainMRIDataset(train_df2, transforms=train_transforms)
    #
    # train_loader2 = DataLoader(train_dataset2, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    print(f"\nNumber of training batches: {len(train_loader)}")
    print(f"Number of validation batches: {len(val_loader)}")

    try:
        images, labels = next(iter(train_loader))
    except NameError:
        images = torch.randn(BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE)

    images = images.to(device)
    with torch.no_grad():
        output = model(images)

    assert output.shape == (BATCH_SIZE, 1), f"Output shape is incorrect! Expected {(BATCH_SIZE, 1)}, but got {output.shape}"

    EPOCHS = 100
    LR = 1e-4
    WEIGHT_DECAY = 1e-6

    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=len(train_loader) * EPOCHS, eta_min=1e-6)


    def train_one_epoch(model, train_loader, loss_fn, optimizer, scheduler, device):
        model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        progress_bar = tqdm(train_loader, desc="Training", total=len(train_loader))

        for images, labels in progress_bar:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            outputs = outputs.squeeze()

            loss = loss_fn(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += loss.item() * images.size(0)

            preds = (torch.sigmoid(outputs) > 0.5).float()
            correct_predictions += (preds == labels).sum().item()
            total_samples += labels.size(0)

            progress_bar.set_postfix(loss=loss.item(), acc=correct_predictions / total_samples)

        epoch_loss = running_loss / total_samples
        epoch_acc = correct_predictions / total_samples
        return epoch_loss, epoch_acc


    def validate_one_epoch(model, val_loader, loss_fn, device):
        model.eval()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        progress_bar = tqdm(val_loader, desc="Validation", total=len(val_loader))

        with torch.no_grad():
            for images, labels in progress_bar:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images).squeeze()
                loss = loss_fn(outputs, labels)

                running_loss += loss.item() * images.size(0)

                preds = (torch.sigmoid(outputs) > 0.5).float()
                correct_predictions += (preds == labels).sum().item()
                total_samples += labels.size(0)

                progress_bar.set_postfix(loss=loss.item(), acc=correct_predictions / total_samples)

        epoch_loss = running_loss / total_samples
        epoch_acc = correct_predictions / total_samples
        return epoch_loss, epoch_acc


    history = defaultdict(list)
    best_val_acc = 0.0
    best_model_state = None

    print("🚀 Starting training!")
    for epoch in range(1, EPOCHS + 1):
        print(f"\n--- Epoch {epoch}/{EPOCHS} ---")

        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, scheduler, device)
        val_loss, val_acc = validate_one_epoch(model, val_loader, loss_fn, device)

        print(f"Epoch {epoch} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Valid Loss: {val_loss:.4f} | Valid Acc: {val_acc:.4f}")
        print(f"  Current LR: {optimizer.param_groups[0]['lr']:.6f}")

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = copy.deepcopy(model.state_dict())
            torch.save(best_model_state, 'best_model.pth')
            print(f"🎉 New best model saved with validation accuracy: {best_val_acc:.4f}")

    print("\n🏁 Training finished!")
    print(f"Best validation accuracy achieved: {best_val_acc:.4f}")\

    model = create_model()
    model.load_state_dict(torch.load('best_model.pth', map_location=device))
    model.to(device)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))

    # Plot Training & Validation Accuracy
    ax1.plot(history['train_acc'], label='Train Accuracy', color='royalblue')
    ax1.plot(history['val_acc'], label='Validation Accuracy', color='darkorange')
    ax1.set_title('Model Accuracy', fontsize=16)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend()
    ax1.grid(True)

    # Plot Training & Validation Loss
    ax2.plot(history['train_loss'], label='Train Loss', color='royalblue')
    ax2.plot(history['val_loss'], label='Validation Loss', color='darkorange')
    ax2.set_title('Model Loss', fontsize=16)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend()
    ax2.grid(True)

    plt.suptitle('Training and Validation Learning Curves', fontsize=20)
    plt.show()