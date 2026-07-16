import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
import random

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from augmentations_basics.datasets import CustomImageDataset
from augmentations_basics.extra_augs import AddGaussianNoise, CutOut
from utils_homework import create_result_folder, save_plot, print_section_header

class RandomBlur:
    def __init__(self, radius_range=(0.5, 2.0)):
        self.radius_range = radius_range
    
    def __call__(self, img):
        from PIL import ImageFilter
        radius = random.uniform(*self.radius_range)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))

class RandomPerspective:
    def __init__(self, distortion_scale=0.3):
        self.distortion_scale = distortion_scale
    
    def __call__(self, img):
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

class AugmentationPipeline:
    def __init__(self, name="pipeline"):
        self.name = name
        self.augmentations = {}
        self.order = []
    
    def add_augmentation(self, name: str, aug, position: int = None):
        if name in self.augmentations:
            print(f"Предупреждение: аугментация '{name}' уже существует, перезаписываем")
        self.augmentations[name] = aug
        if position is None:
            self.order.append(name)
        else:
            self.order.insert(position, name)
        print(f"Добавлена аугментация: {name}")
    
    def remove_augmentation(self, name: str):
        if name in self.augmentations:
            del self.augmentations[name]
            self.order.remove(name)
            print(f"Удалена аугментация: {name}")
        else:
            print(f"Аугментация '{name}' не найдена")
    
    def apply(self, image):
        result = image
        for name in self.order:
            aug = self.augmentations[name]
            result = aug(result)
        return result
    
    def get_augmentations(self):
        return [(name, self.augmentations[name]) for name in self.order]
    
    def __repr__(self):
        return f"AugmentationPipeline(name='{self.name}', аугментаций={len(self.order)})"

def create_light_pipeline():
    pipeline = AugmentationPipeline("light")
    pipeline.add_augmentation('отражение', transforms.RandomHorizontalFlip(p=0.3))
    pipeline.add_augmentation('поворот_легкий', transforms.RandomRotation(degrees=5))
    pipeline.add_augmentation('в_тензор', transforms.ToTensor())
    return pipeline

def create_medium_pipeline():
    pipeline = AugmentationPipeline("medium")
    pipeline.add_augmentation('отражение', transforms.RandomHorizontalFlip(p=0.5))
    pipeline.add_augmentation('поворот', transforms.RandomRotation(degrees=15))
    pipeline.add_augmentation('цвет', transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2))
    pipeline.add_augmentation('обрезка', transforms.RandomCrop(200, padding=20))
    pipeline.add_augmentation('размытие', RandomBlur(radius_range=(0.1, 0.5)))
    pipeline.add_augmentation('в_тензор', transforms.ToTensor())
    return pipeline

def create_heavy_pipeline():
    pipeline = AugmentationPipeline("heavy")
    pipeline.add_augmentation('отражение', transforms.RandomHorizontalFlip(p=0.7))
    pipeline.add_augmentation('поворот', transforms.RandomRotation(degrees=30))
    pipeline.add_augmentation('цвет', transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1))
    pipeline.add_augmentation('обрезка', transforms.RandomCrop(200, padding=30))
    pipeline.add_augmentation('размытие', RandomBlur(radius_range=(0.5, 2.0)))
    pipeline.add_augmentation('перспектива', RandomPerspective(distortion_scale=0.3))
    pipeline.add_augmentation('в_тензор', transforms.ToTensor())
    pipeline.add_augmentation('шум', AddGaussianNoise(mean=0, std=0.05))
    pipeline.add_augmentation('cutout', CutOut(p=0.5, size=(32, 32)))
    return pipeline

def main():
    print_section_header("ЗАДАНИЕ 4: Pipeline аугментаций")
    
    result_folder = create_result_folder('task4')
    
    print("Загрузка датасета...")
    dataset = CustomImageDataset('data/train', target_size=(224, 224))
    
    selected_images = []
    for idx in range(min(4, len(dataset))):
        img, _ = dataset[idx]
        if isinstance(img, torch.Tensor):
            img = transforms.ToPILImage()(img)
        selected_images.append(img)
    
    print("Создание конфигураций pipeline...")
    configs = {
        'light': create_light_pipeline(),
        'medium': create_medium_pipeline(),
        'heavy': create_heavy_pipeline()
    }
    
    print("\nИнформация о пайплайнах:")
    for name, pipeline in configs.items():
        print(f"\nPipeline: {name}")
        print(f"   {pipeline}")
        for aug_name, aug_obj in pipeline.get_augmentations():
            print(f"   - {aug_name}: {aug_obj}")
    
    print("\nПрименение пайплайнов к изображениям...")
    
    config_names = list(configs.keys())
    
    for img_idx, img in enumerate(selected_images):
        n_configs = len(configs)
        fig, axes = plt.subplots(1, n_configs + 1, figsize=(4 * (n_configs + 1), 4))
        
        if n_configs + 1 == 1:
            axes = [axes]
        
        axes[0].imshow(np.array(img) / 255.0)
        axes[0].set_title('Оригинал', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        for row, config_name in enumerate(config_names):
            pipeline = configs[config_name]
            aug_img = pipeline.apply(img.copy())
            if hasattr(aug_img, 'permute'):
                aug_np = aug_img.permute(1, 2, 0).numpy()
                aug_np = np.clip(aug_np, 0, 1)
            else:
                aug_np = np.array(aug_img) / 255.0
            axes[row + 1].imshow(aug_np)
            axes[row + 1].set_title(f'Pipeline: {config_name}', fontsize=12, fontweight='bold')
            axes[row + 1].axis('off')
        
        fig.suptitle(f'Сравнение конфигураций pipeline\nИзображение {img_idx+1}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_plot(fig, result_folder, f'pipeline_comparison_{img_idx+1}')
    
    print("\nДемонстрация работы методов AugmentationPipeline...")
    
    pipeline = AugmentationPipeline("demo")
    pipeline.add_augmentation('отражение', transforms.RandomHorizontalFlip(p=1.0))
    pipeline.add_augmentation('поворот', transforms.RandomRotation(degrees=45))
    pipeline.add_augmentation('в_тензор', transforms.ToTensor())
    
    print(f"\nПайплайн до изменений: {pipeline}")
    print("Аугментации:", [name for name, _ in pipeline.get_augmentations()])
    
    pipeline.remove_augmentation('поворот')
    print(f"\nПайплайн после удаления: {pipeline}")
    print("Аугментации:", [name for name, _ in pipeline.get_augmentations()])
    
    pipeline.add_augmentation('перспектива', RandomPerspective(distortion_scale=0.2), position=1)
    print(f"\nПайплайн после добавления: {pipeline}")
    print("Аугментации:", [name for name, _ in pipeline.get_augmentations()])
    
    test_img = selected_images[0].copy()
    result = pipeline.apply(test_img)
    print(f"\nПрименение пайплайна успешно завершено")
    print(f"   Результат: {type(result)} с формой {result.shape}")
    
    print("\nЗадание 4 выполнено!")
    print(f"Результаты сохранены в: {result_folder}")

if __name__ == "__main__":
    main()