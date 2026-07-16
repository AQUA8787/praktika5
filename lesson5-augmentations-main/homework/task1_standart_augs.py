import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from augmentations_basics.datasets import CustomImageDataset
from utils_homework import create_result_folder, save_plot, print_section_header

def main():
    print_section_header("ЗАДАНИЕ 1: Стандартные аугментации torchvision")
    
    if not os.path.exists('data/train'):
        print("Ошибка: папка 'data/train' не найдена!")
        return
    
    result_folder = create_result_folder('task1')
    
    print("Загрузка датасета...")
    dataset = CustomImageDataset('data/train', target_size=(224, 224))
    class_names = dataset.get_class_names()
    print(f"Найдено классов: {len(class_names)}")
    print(f"Классы: {', '.join(class_names)}")
    print(f"Всего изображений: {len(dataset)}")
    
    print("\nВыбор изображений из каждого класса...")
    selected_images = []
    for class_name in class_names:
        for idx in range(len(dataset)):
            img, label = dataset[idx]
            if class_names[label] == class_name:
                if isinstance(img, torch.Tensor):
                    img = transforms.ToPILImage()(img)
                selected_images.append((class_name, img))
                break
    
    if not selected_images:
        print("Изображения для визуализации не найдены!")
        return
    
    print(f"Выбрано {len(selected_images)} изображений")
    
    print("\nСоздание пайплайна аугментаций...")
    
    standard_augs = [
        ("RandomHorizontalFlip", transforms.RandomHorizontalFlip(p=1.0)),
        ("RandomCrop", transforms.RandomCrop(200, padding=20)),
        ("ColorJitter", transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1)),
        ("RandomRotation", transforms.RandomRotation(degrees=30)),
        ("RandomGrayscale", transforms.RandomGrayscale(p=1.0))
    ]
    
    print("\nВизуализация отдельных аугментаций для первого изображения...")
    class_name, original_img = selected_images[0]
    
    augmented_imgs = []
    titles = []
    
    for name, aug in standard_augs:
        aug_transform = transforms.Compose([
            aug,
            transforms.ToTensor()
        ])
        aug_img = aug_transform(original_img)
        augmented_imgs.append(aug_img)
        titles.append(name)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    
    to_tensor = transforms.ToTensor()
    orig_tensor = to_tensor(original_img)
    resize_transform = transforms.Resize((128, 128), antialias=True)
    orig_resized = resize_transform(orig_tensor)
    orig_np = orig_resized.numpy().transpose(1, 2, 0)
    orig_np = np.clip(orig_np, 0, 1)
    
    axes[0].imshow(orig_np)
    axes[0].set_title("Оригинал", fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    for i, (aug_img, title) in enumerate(zip(augmented_imgs, titles)):
        aug_resized = resize_transform(aug_img)
        aug_np = aug_resized.numpy().transpose(1, 2, 0)
        aug_np = np.clip(aug_np, 0, 1)
        axes[i + 1].imshow(aug_np)
        axes[i + 1].set_title(title, fontsize=12, fontweight='bold')
        axes[i + 1].axis('off')
    
    fig.suptitle(f'Отдельные аугментации для класса: {class_name}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_plot(fig, result_folder, 'individual_augmentations')
    
    print("\nВизуализация всех аугментаций вместе для разных классов...")
    
    combined_pipeline = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomCrop(200, padding=20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor()
    ])
    
    n_rows = min(len(selected_images), 4)
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 4 * n_rows))
    
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for row_idx in range(n_rows):
        class_name, img = selected_images[row_idx]
        
        if isinstance(img, torch.Tensor):
            img = transforms.ToPILImage()(img)
        
        original_np = np.array(img) / 255.0
        
        img_tensor = combined_pipeline(img)
        augmented_np = img_tensor.permute(1, 2, 0).numpy()
        augmented_np = np.clip(augmented_np, 0, 1)
        
        axes[row_idx, 0].imshow(original_np)
        axes[row_idx, 0].set_title(f'Оригинал - {class_name}', fontsize=12)
        axes[row_idx, 0].axis('off')
        
        axes[row_idx, 1].imshow(augmented_np)
        axes[row_idx, 1].set_title(f'Все аугментации - {class_name}', fontsize=12)
        axes[row_idx, 1].axis('off')
    
    fig.suptitle('Сравнение оригиналов и аугментированных изображений', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_plot(fig, result_folder, 'all_augmentations_comparison')
    
    print("\nЗадание 1 выполнено!")
    print(f"Результаты сохранены в: {result_folder}")

if __name__ == "__main__":
    main()