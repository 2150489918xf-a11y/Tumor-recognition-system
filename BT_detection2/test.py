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

# def create_model(num_classes=1):
#     model = timm.create_model(model_name="vit_tiny_patch16_224", pretrained=True, num_classes=num_classes)
#
#     return model


def create_model(num_classes=1):
    model = timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=num_classes)
    in_features = model.head.in_features
    model.head = nn.Linear(in_features, num_classes)

    return model

def get_predictions(model, data_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc="Generating Predictions"):
            images = images.to(device)

            outputs = model(images).squeeze()

            # Get probabilities for ROC curve
            probs = torch.sigmoid(outputs)

            # Get final predictions (0 or 1)
            preds = (probs > 0.5).float()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)
if __name__ == '__main__':
    device = "cuda"
    model = create_model()
    model.load_state_dict(
        torch.load('E:\detection\BT_detection\\vit_tiny_patch16_224\\best_model.pth', map_location=device))
    model.to(device)
    DATA_DIR = './dataset'
    classes = [folder for folder in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, folder))]
    # 查看数据信息

    data = []
    for cls in classes:
        class_path = os.path.join(DATA_DIR, cls)
        for filename in os.listdir(class_path):
            filepath = os.path.join(class_path, filename)
            data.append({'filepath': filepath, 'label': cls})

    df = pd.DataFrame(data)
    df = df.sample(frac=1).reset_index(drop=True)

    IMG_SIZE = 224
    BATCH_SIZE = 32
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=666)

    for train_index, val_index in splitter.split(df, df['label']):
        train_df = df.iloc[train_index]
        val_df = df.iloc[val_index]
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    val_transforms = A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2()
        ])

    # train_dataset = BrainMRIDataset(train_df, transforms=train_transforms)
    val_dataset = BrainMRIDataset(val_df, transforms=val_transforms)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    y_true, y_pred, y_prob = get_predictions(model, val_loader, device)
    target_names = ['No Tumor', 'Yes Tumor']
    print("\n" + "=" * 50)
    print("           Classification Report")
    print("=" * 50 + "\n")
    print(classification_report(y_true, y_pred, target_names=target_names))

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.show()

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='No-Skill Line')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16)
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()

    print(f"\nArea Under the Curve (AUC): {roc_auc:.4f}")

    PATCH_SIZE = 16


    def capture_attention_forward(self, x, *args, **kwargs):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        self.attention_map = attn
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


    last_block = model.blocks[-1]
    last_block.attn.forward = types.MethodType(capture_attention_forward, last_block.attn)


    def visualize_attention(model, image_tensor, original_image, device, true_label, pred_label):
        model.eval()

        image_tensor = image_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image_tensor)

        attn_map = last_block.attn.attention_map
        attn_map = attn_map.mean(dim=1).squeeze(0)

        cls_token_attn = attn_map[0, 1:]

        grid_size = int(np.sqrt(cls_token_attn.shape[0]))
        attn_grid = cls_token_attn.cpu().numpy().reshape(grid_size, grid_size)

        resized_attn = cv2.resize(attn_grid, (original_image.shape[1], original_image.shape[0]))
        resized_attn = (resized_attn - resized_attn.min()) / (resized_attn.max() - resized_attn.min())

        heatmap = cv2.applyColorMap(np.uint8(255 * resized_attn), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        superimposed_img = cv2.addWeighted(original_image, 0.6, heatmap, 0.4, 0)

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        class_names = {0: 'No Tumor', 1: 'Yes Tumor'}

        ax1.imshow(original_image)
        ax1.set_title("Original Image", fontsize=14)
        ax1.axis('off')

        ax2.imshow(heatmap)
        ax2.set_title("Attention Heatmap", fontsize=14)
        ax2.axis('off')

        ax3.imshow(superimposed_img)
        ax3.set_title("Superimposed View", fontsize=14)
        ax3.axis('off')

        plt.suptitle(f"True: {class_names[true_label]} | Predicted: {class_names[pred_label]}", fontsize=18)
        plt.show()


    correct_yes_idx = np.where((y_true == 1) & (y_pred == 1))[0]
    correct_no_idx = np.where((y_true == 0) & (y_pred == 0))[0]
    incorrect_idx = np.where(y_true != y_pred)[0]

    indices_to_show = []
    if len(correct_yes_idx) > 0: indices_to_show.append(correct_yes_idx[0])
    if len(correct_no_idx) > 0: indices_to_show.append(correct_no_idx[0])
    if len(incorrect_idx) > 0: indices_to_show.append(incorrect_idx[0])

    for idx in indices_to_show:
        img_tensor, label = val_dataset[idx]

        filepath = val_df.loc[idx, 'filepath']
        original_img = np.array(Image.open(filepath).convert('RGB'))  # Read with PIL

        true_label = int(y_true[idx])
        pred_label = int(y_pred[idx])

        visualize_attention(model, img_tensor, original_img, device, true_label, pred_label)