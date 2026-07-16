import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from augmentations_basics.datasets import CustomImageDataset
from augmentations_basics.extra_augs import (
    AddGaussianNoise, 
    RandomErasingCustom, 
    CutOut,
    Solarize,
    Posterize,
    AutoContrast,
    ElasticTransform
)
from utils_homework import create_result_folder, save_plot, print_section_header

class RandomBlur:
    def __init__(self, radius_range=(0.5, 2.0)):
        self.radius_range = radius_range
    
    def __call__(self, img):
        from PIL import ImageFilter
        import random
        radius = random.uniform(*self.radius_range)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))

class RandomPerspective:
    def __init__(self, distortion_scale=0.3):
        self.distortion_scale = distortion_scale
    
    def __call__(self, img):
        import random
        width, height = img.size
        scale = self.distortion_scale
        points = [
            (random.uniform(0, scale) * width, random.uniform(0, scale) * height),
            (random.uniform(1-scale, 1) * width, random.uniform(0, scale) * height),
            (random.uniform(1-scale, 1) * width, random.uniform(1-scale, 1) * height),
            (random.uniform(0, scale) * width, random.uniform(1-scale, 1) * height)
        ]
        coeffs = [
            (points[1][0] - points[2][0]) / width,
            (points[1][1] - points[2][1]) / height,
            points[2][0] / width,
            (points[3][0] - points[2][0]) / width,
            (points[3][1] - points[2][1]) / height,
            points[2][1] / height,
            0, 0
        ]
        return img.transform((width, height), Image.Transform.PERSPECTIVE, 
                           coeffs, resample=Image.Resampling.BICUBIC)

class RandomBrightnessContrast:
    def __init__(self, brightness_range=(0.7, 1.3), contrast_range=(0.7, 1.3)):
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
    
    def __call__(self, img):
        import random
        from PIL import ImageEnhance
        brightness = random.uniform(*self.brightness_range)
        contrast = random.uniform(*self.contrast_range)
        img = ImageEnhance.Brightness(img).enhance(brightness)
        img = ImageEnhance.Contrast(img).enhance(contrast)
        return img

def create_custom_augs_dict():
    return {
        'Оригинал': transforms.Compose([transforms.ToTensor()]),
        'Размытие': transforms.Compose([
            RandomBlur(radius_range=(0.5, 2.0)),
            transforms.ToTensor()
        ]),
        'Перспектива': transforms.Compose([
            RandomPerspective(distortion_scale=0.3),
            transforms.ToTensor()
        ]),
        'Яркость/Контраст': transforms.Compose([
            RandomBrightnessContrast(brightness_range=(0.5, 1.5), contrast_range=(0.5, 1.5)),
            transforms.ToTensor()
        ])
    }

def create_extra_augs_dict():
    return {
        'Гауссов шум': transforms.Compose([
            transforms.ToTensor(),
            AddGaussianNoise(mean=0, std=0.2)
        ]),
        'RandomErasing': transforms.Compose([
            transforms.ToTensor(),
            RandomErasingCustom(p=1.0, scale=(0.02, 0.2))
        ]),
        'CutOut': transforms.Compose([
            transforms.ToTensor(),
            CutOut(p=1.0, size=(32, 32))
        ]),
        'Solarize': transforms.Compose([
            transforms.ToTensor(),
            Solarize(threshold=128)
        ])
    }

def apply_transforms(image, transforms_dict):
    results = []
    for name, transform in transforms_dict.items():
        if name == 'Оригинал':
            tensor = transforms.ToTensor()(image)
        else:
            tensor = transform(image)
        img_np = tensor.permute(1, 2, 0).numpy()
        img_np = np.clip(img_np, 0, 1)
        results.append((name, img_np))
    return results

def main():
    print_section_header("ЗАДАНИЕ 2: Кастомные аугментации")
    
    result_folder = create_result_folder('task2')
    
    print("Загрузка датасета...")
    dataset = CustomImageDataset('data/train', target_size=(224, 224))
    class_names = dataset.get_class_names()
    
    print("Выбор изображений...")
    selected_images = []
    for class_name in class_names[:3]:
        for idx in range(len(dataset)):
            img, label = dataset[idx]
            if class_names[label] == class_name:
                if isinstance(img, torch.Tensor):
                    img = transforms.ToPILImage()(img)
                selected_images.append((class_name, img))
                break
    
    custom_augs = create_custom_augs_dict()
    extra_augs = create_extra_augs_dict()
    
    print("\nВизуализация кастомных аугментаций...")
    
    for class_name, img in selected_images:
        results = apply_transforms(img, custom_augs)
        n_images = len(results)
        cols = 4
        rows = (n_images + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
        axes = axes.flatten() if rows * cols > 1 else [axes]
        
        for idx, (name, img_np) in enumerate(results):
            axes[idx].imshow(img_np)
            axes[idx].set_title(name, fontsize=12, fontweight='bold')
            axes[idx].axis('off')
        
        for idx in range(n_images, len(axes)):
            axes[idx].axis('off')
        
        fig.suptitle(f'Кастомные аугментации - Класс: {class_name}', fontsize=16, fontweight='bold')
        plt.tight_layout()
        save_plot(fig, result_folder, f'custom_augs_{class_name}')
    
    print("\nСравнение с готовыми аугментациями из extra_augs.py...")
    
    class_name, img = selected_images[0]
    custom_results = apply_transforms(img, custom_augs)
    extra_results = apply_transforms(img, extra_augs)
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    for idx in range(4):
        if idx < len(custom_results) and idx + 1 < len(custom_results):
            name, img_np = custom_results[idx + 1]
            axes[0, idx].imshow(img_np)
            axes[0, idx].set_title(f'Кастомная: {name}', fontsize=10, fontweight='bold')
            axes[0, idx].axis('off')
    
    for idx in range(4):
        if idx < len(extra_results):
            name, img_np = extra_results[idx]
            axes[1, idx].imshow(img_np)
            axes[1, idx].set_title(f'Готовая: {name}', fontsize=10, fontweight='bold')
            axes[1, idx].axis('off')
    
    fig.suptitle(f'Сравнение кастомных и готовых аугментаций\nКласс: {class_name}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_plot(fig, result_folder, 'custom_vs_extra_comparison')
    
    print("\nСоздание комбинированного пайплайна кастомных аугментаций...")
    
    combined_pipeline = transforms.Compose([
        RandomBlur(radius_range=(0.5, 1.5)),
        RandomPerspective(distortion_scale=0.2),
        RandomBrightnessContrast(brightness_range=(0.8, 1.2), contrast_range=(0.8, 1.2)),
        transforms.ToTensor()
    ])
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    for idx, (class_name, img) in enumerate(selected_images):
        original_np = np.array(img) / 255.0
        aug_tensor = combined_pipeline(img)
        aug_np = aug_tensor.permute(1, 2, 0).numpy()
        aug_np = np.clip(aug_np, 0, 1)
        
        axes[0, idx].imshow(original_np)
        axes[0, idx].set_title(f'Оригинал - {class_name}', fontsize=12)
        axes[0, idx].axis('off')
        
        axes[1, idx].imshow(aug_np)
        axes[1, idx].set_title(f'Комбинированные кастомные - {class_name}', fontsize=12)
        axes[1, idx].axis('off')
    
    fig.suptitle('Комбинированный пайплайн кастомных аугментаций', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_plot(fig, result_folder, 'combined_custom_augmentations')
    
    print("\nЗадание 2 выполнено!")
    print(f"Результаты сохранены в: {result_folder}")

if __name__ == "__main__":
    main()