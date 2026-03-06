import sys
import os

# 添加当前目录到路径
sys.path.append(os.path.dirname(__file__))

from model import model, device, predict

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    result = predict(model, image_path, device)
    print(result)
