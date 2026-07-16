import os
import sys
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
import gc

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from augmentations_basics.datasets import CustomImageDataset
from utils_homework import create_result_folder, save_plot, print_section_header

def measure_time_and_memory(func, *args, **kwargs):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    start_time = time.time()
    result = func(*args, **kwargs)
    end_time = time.time()
    memory_used = 0
    try:
        import sys as sys_module
        memory_used = sys_module.getsizeof(result) / 1024 / 1024
    except:
        memory_used = 0
    return result, end_time - start_time, memory_used

def measure_augmentation_performance(images, size):
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor()
    ])
    
    def apply_transforms():
        results = []
        for img in images:
            results.append(transform(img))
        return results
    
    results, elapsed_time, memory_used = measure_time_and_memory(apply_transforms)
    return elapsed_time, memory_used, len(results)

def main():
    print_section_header("ЗАДАНИЕ 5: Эксперимент с размерами")
    
    result_folder = create_result_folder('task5')
    
    print("Загрузка датасета...")
    dataset = CustomImageDataset('data/train', target_size=(224, 224))
    
    n_samples = min(100, len(dataset))
    print(f"Выбор {n_samples} изображений для эксперимента...")
    
    images = []
    for idx in range(n_samples):
        img, _ = dataset[idx]
        if isinstance(img, torch.Tensor):
            img = transforms.ToPILImage()(img)
        images.append(img)
    
    sizes = [64, 128, 224, 384, 512]
    
    print("\nЗапуск эксперимента...")
    results = {}
    
    for size in sizes:
        print(f"\nТестирование размера {size}x{size}...")
        elapsed_time, memory_used, n_processed = measure_augmentation_performance(images, size)
        
        results[size] = {
            'time': elapsed_time,
            'memory': memory_used,
            'n_images': n_processed,
            'time_per_image': elapsed_time / n_processed,
            'memory_per_image': memory_used / n_processed
        }
        
        print(f"   Время: {elapsed_time:.2f} сек")
        print(f"   Память: {memory_used:.2f} МБ")
        print(f"   Время на изображение: {elapsed_time/n_processed:.4f} сек")
        print(f"   Память на изображение: {memory_used/n_processed:.2f} МБ")
    
    print("\nВизуализация результатов...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    sizes_list = list(results.keys())
    times = [results[s]['time'] for s in sizes_list]
    times_per_img = [results[s]['time_per_image'] for s in sizes_list]
    memories = [results[s]['memory'] for s in sizes_list]
    memories_per_img = [results[s]['memory_per_image'] for s in sizes_list]
    
    axes[0, 0].plot(sizes_list, times, 'b-o', linewidth=2, markersize=8)
    axes[0, 0].set_title('Время выполнения от размера изображения', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Размер изображения (px)')
    axes[0, 0].set_ylabel('Время (секунды)')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(sizes_list, times_per_img, 'r-o', linewidth=2, markersize=8)
    axes[0, 1].set_title('Время на одно изображение', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Размер изображения (px)')
    axes[0, 1].set_ylabel('Время (секунды)')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(sizes_list, memories, 'g-o', linewidth=2, markersize=8)
    axes[1, 0].set_title('Потребление памяти', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Размер изображения (px)')
    axes[1, 0].set_ylabel('Память (МБ)')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(sizes_list, memories_per_img, 'm-o', linewidth=2, markersize=8)
    axes[1, 1].set_title('Память на одно изображение', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Размер изображения (px)')
    axes[1, 1].set_ylabel('Память (МБ)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_plot(fig, result_folder, 'performance_metrics')
    
    print("\nСводная таблица результатов:")
    print(f"{'Размер':<12} {'Время (сек)':<15} {'Время/изобр':<15} {'Память (МБ)':<15} {'Память/изобр':<15}")
    print("-" * 72)
    
    for size in sizes_list:
        r = results[size]
        print(f"{size}x{size:<6} {r['time']:<15.2f} {r['time_per_image']:<15.4f} "
              f"{r['memory']:<15.2f} {r['memory_per_image']:<15.2f}")
    
    print("\nВизуализация изображений разных размеров...")
    
    sample_img = images[0]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, size in enumerate(sizes[:6]):
        resized = sample_img.resize((size, size), Image.Resampling.LANCZOS)
        axes[idx].imshow(np.array(resized))
        axes[idx].set_title(f'{size}x{size}', fontsize=14, fontweight='bold')
        axes[idx].axis('off')
    
    fig.suptitle('Примеры изображений разных размеров', fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_plot(fig, result_folder, 'image_sizes_example')
    
    print("\nАнализ рекомендуемого размера:")
    optimal_size = 224
    if optimal_size in results:
        print(f"   Рекомендуемый размер: {optimal_size}x{optimal_size}")
        print(f"   Время обработки: {results[optimal_size]['time']:.2f} сек")
        print(f"   Память: {results[optimal_size]['memory']:.2f} МБ")
        print(f"   Скорость: {1000 * results[optimal_size]['time_per_image']:.2f} мс/изобр")
    
    efficiencies = []
    for size in sizes_list:
        efficiency = results[size]['time_per_image'] / (size * size)
        efficiencies.append((size, efficiency))
    
    best_efficiency = min(efficiencies, key=lambda x: x[1])
    print(f"\n   Наиболее эффективный размер: {best_efficiency[0]}x{best_efficiency[0]}")
    print(f"   Эффективность: {best_efficiency[1]:.8f} сек/пиксель")
    
    print("\nЗадание 5 выполнено!")
    print(f"Результаты сохранены в: {result_folder}")

if __name__ == "__main__":
    main()