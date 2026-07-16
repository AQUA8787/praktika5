import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from augmentations_basics.datasets import CustomImageDataset
from utils_homework import create_result_folder, save_plot, print_section_header

def get_class_distribution(dataset):
    class_counts = {}
    class_names = dataset.get_class_names()
    for name in class_names:
        class_counts[name] = 0
    for idx in range(len(dataset)):
        _, label = dataset[idx]
        class_name = class_names[label]
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    return class_counts

def analyze_image_sizes(dataset):
    widths = []
    heights = []
    print("Анализ размеров изображений...")
    for idx in range(min(len(dataset), 100)):
        try:
            img, _ = dataset[idx]
            if isinstance(img, torch.Tensor):
                img = transforms.ToPILImage()(img)
            w, h = img.size
            widths.append(w)
            heights.append(h)
        except Exception as e:
            print(f"Ошибка загрузки изображения {idx}: {e}")
    
    if widths:
        widths = np.array(widths)
        heights = np.array(heights)
        min_size = min(widths.min(), heights.min())
        max_size = max(widths.max(), heights.max())
        avg_width = widths.mean()
        avg_height = heights.mean()
        print(f"   Минимальный размер: {min_size}px")
        print(f"   Максимальный размер: {max_size}px")
        print(f"   Средняя ширина: {avg_width:.1f}px")
        print(f"   Средняя высота: {avg_height:.1f}px")
        return widths, heights, min_size, max_size, (avg_width, avg_height)
    else:
        return None, None, 0, 0, (0, 0)

def main():
    print_section_header("ЗАДАНИЕ 3: Анализ датасета")
    
    result_folder = create_result_folder('task3')
    
    print("Загрузка датасета...")
    train_dataset = CustomImageDataset('data/train', target_size=(224, 224))
    val_dataset = CustomImageDataset('data/val', target_size=(224, 224))
    test_dataset = CustomImageDataset('data/test', target_size=(224, 224))
    
    print("\nПодсчет изображений по классам...")
    
    train_counts = get_class_distribution(train_dataset)
    val_counts = get_class_distribution(val_dataset)
    test_counts = get_class_distribution(test_dataset)
    
    all_classes = sorted(set(train_counts.keys()) | set(val_counts.keys()) | set(test_counts.keys()))
    
    print("\nРаспределение изображений по классам:")
    print(f"{'Класс':<20} {'Train':<10} {'Val':<10} {'Test':<10} {'Всего':<10}")
    print("-" * 60)
    
    totals = {}
    for class_name in all_classes:
        train_c = train_counts.get(class_name, 0)
        val_c = val_counts.get(class_name, 0)
        test_c = test_counts.get(class_name, 0)
        total = train_c + val_c + test_c
        totals[class_name] = total
        print(f"{class_name:<20} {train_c:<10} {val_c:<10} {test_c:<10} {total:<10}")
    
    print("-" * 60)
    print(f"{'ИТОГО':<20} {sum(train_counts.values()):<10} {sum(val_counts.values()):<10} {sum(test_counts.values()):<10} {sum(totals.values()):<10}")
    
    print("\nСоздание визуализаций...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    classes_train = list(train_counts.keys())
    counts_train = list(train_counts.values())
    axes[0, 0].bar(classes_train, counts_train, color='skyblue', edgecolor='navy')
    axes[0, 0].set_title('Распределение классов в Train', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Классы')
    axes[0, 0].set_ylabel('Количество изображений')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    classes_val = list(val_counts.keys())
    counts_val = list(val_counts.values())
    axes[0, 1].bar(classes_val, counts_val, color='lightgreen', edgecolor='darkgreen')
    axes[0, 1].set_title('Распределение классов в Val', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Классы')
    axes[0, 1].set_ylabel('Количество изображений')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    classes_test = list(test_counts.keys())
    counts_test = list(test_counts.values())
    axes[1, 0].bar(classes_test, counts_test, color='lightcoral', edgecolor='darkred')
    axes[1, 0].set_title('Распределение классов в Test', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Классы')
    axes[1, 0].set_ylabel('Количество изображений')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    classes_total = list(totals.keys())
    counts_total = list(totals.values())
    axes[1, 1].bar(classes_total, counts_total, color='gold', edgecolor='darkgoldenrod')
    axes[1, 1].set_title('Общее распределение классов', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Классы')
    axes[1, 1].set_ylabel('Количество изображений')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    save_plot(fig, result_folder, 'class_distribution')
    
    print("\nАнализ размеров изображений...")
    widths, heights, min_size, max_size, (avg_width, avg_height) = analyze_image_sizes(train_dataset)
    
    if widths is not None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        axes[0].hist(widths, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
        axes[0].axvline(avg_width, color='red', linestyle='dashed', linewidth=2, 
                       label=f'Среднее: {avg_width:.1f}px')
        axes[0].set_title('Распределение ширин изображений', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Ширина (пиксели)')
        axes[0].set_ylabel('Количество изображений')
        axes[0].legend()
        
        axes[1].hist(heights, bins=30, color='seagreen', edgecolor='black', alpha=0.7)
        axes[1].axvline(avg_height, color='red', linestyle='dashed', linewidth=2,
                       label=f'Среднее: {avg_height:.1f}px')
        axes[1].set_title('Распределение высот изображений', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Высота (пиксели)')
        axes[1].set_ylabel('Количество изображений')
        axes[1].legend()
        
        plt.tight_layout()
        save_plot(fig, result_folder, 'image_size_distribution')
    
    print("\nДополнительная статистика:")
    print(f"   Всего изображений в train: {len(train_dataset)}")
    print(f"   Всего изображений в val: {len(val_dataset)}")
    print(f"   Всего изображений в test: {len(test_dataset)}")
    print(f"   Всего классов: {len(all_classes)}")
    if widths is not None:
        print(f"   Минимальный размер: {min_size}px")
        print(f"   Максимальный размер: {max_size}px")
        print(f"   Средний размер: {avg_width:.1f}x{avg_height:.1f}px")
    
    print("\nЗадание 3 выполнено!")
    print(f"Результаты сохранены в: {result_folder}")

if __name__ == "__main__":
    main()