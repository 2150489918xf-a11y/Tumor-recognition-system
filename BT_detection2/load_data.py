import os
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

sns.set_style("darkgrid")
warnings.filterwarnings('ignore')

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

df.info()
# 查看肿瘤和非肿瘤图片

plt.figure(figsize=(15, 8))
n_samples = 5
yes_samples = df[df['label'] == 'yes'].sample(n_samples)

for i, row in enumerate(yes_samples.iterrows()):
    filepath = row[1]['filepath']
    img = cv2.imread(filepath)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.subplot(2, n_samples, i + 1)
    plt.imshow(img)
    plt.title(f"Tumor Detected\n(Class: yes)")
    plt.axis('off')

no_samples = df[df['label'] == 'no'].sample(n_samples)
for i, row in enumerate(no_samples.iterrows()):
    filepath = row[1]['filepath']
    img = cv2.imread(filepath)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.subplot(2, n_samples, n_samples + i + 1)
    plt.imshow(img)
    plt.title(f"No Tumor\n(Class: no)")
    plt.axis('off')

plt.tight_layout()
plt.show()

class_counts = df['label'].value_counts()

fig_pie = px.pie(
    names=class_counts.index,
    values=class_counts.values,
    title='Class Distribution of Brain Tumor MRI',
    color_discrete_sequence=px.colors.qualitative.Pastel
)
fig_pie.update_traces(textposition='inside', textinfo='percent+label')
fig_pie.show()

plt.figure(figsize=(8, 6))
sns.countplot(x='label', data=df, palette='viridis')
plt.title('Count of Images per Class')
plt.xlabel('Class Label')
plt.ylabel('Number of Images')
plt.show()

print(class_counts)

heights = []
widths = []

for filepath in tqdm(df['filepath'], desc="Reading image dimensions"):
    try:
        img = cv2.imread(filepath)
        h, w, _ = img.shape
        heights.append(h)
        widths.append(w)
    except Exception as e:
        print(f"Could not read {filepath}: {e}")

df['height'] = heights
df['width'] = widths

plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)
sns.histplot(df['height'], kde=True, color='skyblue').set_title('Distribution of Image Heights')
plt.subplot(1, 2, 2)
sns.histplot(df['width'], kde=True, color='salmon').set_title('Distribution of Image Widths')
plt.show()

IMG_SIZE = 224
avg_yes = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.float64)
avg_no = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.float64)

count_yes = len(df[df['label'] == 'yes'])
count_no = len(df[df['label'] == 'no'])

for filepath in tqdm(df[df['label'] == 'yes']['filepath'], desc="Averaging 'yes' images"):
    img = cv2.imread(filepath)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    avg_yes += img / count_yes

for filepath in tqdm(df[df['label'] == 'no']['filepath'], desc="Averaging 'no' images"):
    img = cv2.imread(filepath)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    avg_no += img / count_no

avg_yes_img = np.array(np.round(avg_yes), dtype=np.uint8)
avg_no_img = np.array(np.round(avg_no), dtype=np.uint8)

print("\nDisplaying the 'average' brain MRI for each class:")
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.imshow(avg_no_img)
plt.title('Average Non-Tumorous Brain')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(avg_yes_img)
plt.title('Average Tumorous Brain')
plt.axis('off')

plt.suptitle('Mean Image Representation by Class', fontsize=16)
plt.show()