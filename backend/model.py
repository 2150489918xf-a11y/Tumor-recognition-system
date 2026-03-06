import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import os

# 定义模型结构
class MobileNetV3Small(nn.Module):
    def __init__(self, num_classes=2):
        super(MobileNetV3Small, self).__init__()
        # 这里应该是完整的模型定义
        # 由于模型文件已经训练好，我们只需要加载即可
        pass

# 加载模型
def load_model(model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = torch.load(model_path, map_location=device)
    model.eval()
    return model, device

# 预处理图像
def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0)
    return image

# 预测函数
def predict(model, image_path, device):
    image = preprocess_image(image_path)
    image = image.to(device)
    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
    return predicted.item()

# 模型路径
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'BT_detection2', 'best_model.pth')

# 加载模型
model, device = load_model(MODEL_PATH)
print(f"Model loaded successfully on {device}")
