import os
import sys

import matplotlib.pyplot as plt
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

# 定义Vgg19类
class Vgg19(torch.nn.Module):
    def __init__(self, requires_grad=False, use_pretrained_weights=False):
        super(Vgg19, self).__init__()
        # 默认不下载权重（很多环境/容器下无网络），需要时再显式开启。
        weights = models.VGG19_Weights.DEFAULT if use_pretrained_weights else None
        self.vgg_pretrained_features = models.vgg19(weights=weights).features
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, X, indices=None):
        if indices is None:
            indices = [2, 7, 12, 21, 30]
        out = []
        
        for i in range(indices[-1]):
            X = self.vgg_pretrained_features[i](X)
            if (i + 1) in indices:
                out.append(X)

        return out

def visualize_feature_channels(feature_map, title="Feature Channels", out_dir=None):
    """
    可视化特征图的所有通道
    Args:
        feature_map: 特征图张量，形状为 [batch_size, channels, height, width]
        title: 图表标题
    """
    # 获取特征图的形状
    batch_size, channels, height, width = feature_map.shape
    
    # 计算需要显示的行数和列数
    cols = min(16, channels)  # 每行最多显示16个通道
    rows = (channels + cols - 1) // cols  # 计算需要的行数
    
    # 创建子图
    fig, axes = plt.subplots(rows, cols, figsize=(cols, rows))
    fig.suptitle(title, fontsize=16)
    
    # 如果只有一行或一列，确保axes是二维数组
    if rows == 1:
        axes = axes.reshape(1, -1)
    if cols == 1:
        axes = axes.reshape(-1, 1)
    
    # 遍历所有通道
    for i in range(channels):
        row = i // cols
        col = i % cols
        
        # 获取第i个通道的特征图
        channel_map = feature_map[0, i, :, :].detach().cpu().numpy()
        
        # 显示特征图
        axes[row, col].imshow(channel_map, cmap='viridis')
        axes[row, col].set_title(f'Channel {i}')
        axes[row, col].axis('off')
    
    # 隐藏多余的子图
    for i in range(channels, rows * cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    if out_dir is None:
        out_dir = os.path.join("outputs", "visualize_features")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{title.replace(' ', '_')}.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"可视化结果已保存为: {out_path}")
    # plt.show()  # 注释掉show，因为在某些环境中可能无法显示

def main():
    # 允许从任意目录执行：固定到项目根目录
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(project_root)
    sys.path.insert(0, project_root)

    # 加载预训练的VGG19模型
    use_pretrained = os.environ.get("MAMBARR_VGG_PRETRAINED", "").lower() in {"1", "true", "yes"}
    vgg = Vgg19(requires_grad=False, use_pretrained_weights=use_pretrained)
    vgg.eval()
    
    # 图像预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # 检查是否有示例图片，如果没有则创建一个
    image_path = os.path.join(project_root, "example_image.jpg")
    if not os.path.exists(image_path):
        # 创建一个随机图像作为示例
        random_image = torch.rand(3, 224, 224)
        save_transform = transforms.ToPILImage()
        img = save_transform(random_image)
        img.save(image_path)
        print(f"创建了一个示例图像: {image_path}")
    
    # 加载图像
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0)  # 添加batch维度
    
    # 提取特征
    with torch.no_grad():
        features = vgg(img_tensor)
    
    # 可视化第一个特征图（第一个卷积块后的特征）的所有通道
    if len(features) > 0:
        first_feature = features[0]  # 第一个特征图
        print(f"第一个特征图的形状: {first_feature.shape}")
        visualize_feature_channels(first_feature, "First Feature Map - All Channels")
    else:
        print("没有提取到特征")

if __name__ == "__main__":
    main()
