import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import transforms, models
from tqdm import tqdm
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from augmentations_basics.datasets import CustomImageDataset
from utils_homework import create_result_folder, save_plot, print_section_header

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Используется устройство: {device}")

def create_data_loaders(batch_size=32, image_size=224):
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    print("Загрузка датасетов...")
    
    if not os.path.exists('data/train'):
        print("Ошибка: папка 'data/train' не найдена!")
        return None, None, 0
    
    full_dataset = CustomImageDataset('data/train', transform=train_transform, target_size=(image_size, image_size))
    num_classes = len(full_dataset.get_class_names())
    print(f"   Найдено классов: {num_classes}")
    print(f"   Всего изображений в train: {len(full_dataset)}")
    
    if os.path.exists('data/val') and len(os.listdir('data/val')) > 0:
        val_dataset = CustomImageDataset('data/val', transform=val_transform, target_size=(image_size, image_size))
        train_dataset = full_dataset
        print(f"   Всего изображений в val: {len(val_dataset)}")
    else:
        print("   Папка 'data/val' пуста или не найдена, создаем валидационную выборку из train...")
        
        val_size = max(1, int(0.2 * len(full_dataset)))
        train_size = len(full_dataset) - val_size
        
        if train_size < 1 or val_size < 1:
            print("   Ошибка: слишком мало данных для разделения!")
            return None, None, 0
        
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        val_dataset.dataset.transform = val_transform
        
        print(f"   Создано train: {len(train_dataset)}, val: {len(val_dataset)}")
    
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        print("   Ошибка: пустые датасеты!")
        return None, None, 0
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    
    return train_loader, val_loader, num_classes

def create_model(model_name='resnet18', num_classes=10, pretrained=True):
    print(f"Создание модели {model_name}...")
    
    if model_name == 'resnet18':
        model = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'resnet34':
        model = models.resnet34(weights='IMAGENET1K_V1' if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(weights='IMAGENET1K_V1' if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_name == 'mobilenet_v3_small':
        model = models.mobilenet_v3_small(weights='IMAGENET1K_V1' if pretrained else None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    else:
        raise ValueError(f"Неизвестная модель: {model_name}")
    
    return model.to(device)

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    if len(loader) == 0:
        return 0, 0
    
    progress_bar = tqdm(loader, desc='Обучение')
    for x, y in progress_bar:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = out.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()
        
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy

def validate(model, loader, criterion):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    if len(loader) == 0:
        return 0, 0
    
    with torch.no_grad():
        progress_bar = tqdm(loader, desc='Валидация')
        for x, y in progress_bar:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            
            total_loss += loss.item()
            _, predicted = out.max(1)
            total += y.size(0)
            correct += predicted.eq(y).sum().item()
            
            progress_bar.set_postfix({
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    avg_loss = total_loss / len(loader) if len(loader) > 0 else 0
    accuracy = 100. * correct / total if total > 0 else 0
    return avg_loss, accuracy

def main():
    print_section_header("ЗАДАНИЕ 6: Дообучение предобученных моделей")
    
    result_folder = create_result_folder('task6')
    
    BATCH_SIZE = 32
    IMAGE_SIZE = 224
    MODEL_NAME = 'resnet18'
    N_EPOCHS = 5
    LEARNING_RATE = 1e-3
    
    print(f"Параметры обучения:")
    print(f"   Модель: {MODEL_NAME}")
    print(f"   Размер изображений: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"   Размер батча: {BATCH_SIZE}")
    print(f"   Количество эпох: {N_EPOCHS}")
    print(f"   Скорость обучения: {LEARNING_RATE}")
    
    train_loader, val_loader, num_classes = create_data_loaders(BATCH_SIZE, IMAGE_SIZE)
    
    if train_loader is None or val_loader is None:
        print("Ошибка: не удалось создать загрузчики данных!")
        return
    
    if len(train_loader) == 0 or len(val_loader) == 0:
        print("Ошибка: загрузчики данных пусты!")
        return
    
    model = create_model(MODEL_NAME, num_classes, pretrained=True)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Параметры модели:")
    print(f"   Всего: {total_params:,}")
    print(f"   Обучаемые: {trainable_params:,}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    criterion = nn.CrossEntropyLoss()
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'lr': []
    }
    
    print(f"\nНачало обучения на {N_EPOCHS} эпох...")
    print("=" * 60)
    
    best_val_acc = 0
    start_time = time.time()
    
    for epoch in range(1, N_EPOCHS + 1):
        print(f"\nЭпоха {epoch}/{N_EPOCHS}")
        print("-" * 40)
        
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = validate(model, val_loader, criterion)
        
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(optimizer.param_groups[0]['lr'])
        
        print(f"\nРезультаты эпохи {epoch}:")
        print(f"   Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"   Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"   Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(result_folder, 'best_model.pth'))
            print(f"   Новая лучшая модель сохранена! (Acc: {val_acc:.2f}%)")
    
    total_time = time.time() - start_time
    print(f"\nОбщее время обучения: {total_time:.2f} секунд")
    print(f"Лучшая точность на валидации: {best_val_acc:.2f}%")
    
    print("\nВизуализация процесса обучения...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epochs = range(1, N_EPOCHS + 1)
    
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Train Loss')
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', linewidth=2, label='Val Loss')
    axes[0, 0].set_title('Потери (Loss)', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Эпоха')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(epochs, history['train_acc'], 'b-', linewidth=2, label='Train Acc')
    axes[0, 1].plot(epochs, history['val_acc'], 'r-', linewidth=2, label='Val Acc')
    axes[0, 1].set_title('Точность (Accuracy)', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Эпоха')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(epochs, history['lr'], 'g-', linewidth=2)
    axes[1, 0].set_title('Скорость обучения (Learning Rate)', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Эпоха')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(epochs, history['train_acc'], 'b-', linewidth=2, label='Train')
    axes[1, 1].plot(epochs, history['val_acc'], 'r-', linewidth=2, label='Validation')
    axes[1, 1].fill_between(epochs, history['train_acc'], history['val_acc'], alpha=0.2, color='gray')
    axes[1, 1].set_title('Сравнение точности на Train и Validation', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Эпоха')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_plot(fig, result_folder, 'training_history')
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'history': history,
        'best_val_acc': best_val_acc,
        'model_name': MODEL_NAME,
        'num_classes': num_classes
    }, os.path.join(result_folder, 'final_model_checkpoint.pth'))
    
    print("\nЗадание 6 выполнено!")
    print(f"Результаты сохранены в: {result_folder}")
    print(f"   - best_model.pth: Лучшая модель")
    print(f"   - final_model_checkpoint.pth: Полный чекпоинт")
    print(f"   - training_history.png: Графики обучения")

if __name__ == "__main__":
    main()