import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'
import cv2

import timm
import torch

import pandas as pd
import numpy as np
import albumentations as A

from tqdm import tqdm

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
import time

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


# def create_model(num_classes=1):
#     model = timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=num_classes)
#     in_features = model.head.in_features
#     model.head = nn.Linear(in_features, num_classes)
#
#     return model

def get_predictions(model, data_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    total_time = 0.0  # 用于累计每张图片的推理时间
    total_samples = 0  # 用于累计样本总数
    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc="Generating Predictions"):
            images = images.to(device)
            # 记录推理开始时间
            start_time = time.time()
            outputs = model(images).squeeze()
            # 记录推理结束时间
            end_time = time.time()
            # 计算本次推理的时间并累加
            inference_time = end_time - start_time
            total_time += inference_time
            total_samples += images.size(0)

            # Get probabilities for ROC curve
            probs = torch.sigmoid(outputs)

            # Get final predictions (0 or 1)
            preds = (probs > 0.5).float()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    # 计算平均推理时间
    avg_inference_time_per_image = total_time / total_samples
    print(f"Average inference time per image: {avg_inference_time_per_image:.6f} seconds")

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)
if __name__ == '__main__':
    device = "cuda"
    model = create_model()
    model.load_state_dict(
        torch.load('E:\detection\BT_detection2\\tinynet_e\\best_model.pth', map_location=device))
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


