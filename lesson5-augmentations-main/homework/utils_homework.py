import os
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from typing import List, Tuple, Dict, Any
import gc

def create_result_folder(task_name: str) -> str:
    folder_path = os.path.join('results', task_name)
    os.makedirs(folder_path, exist_ok=True)
    return folder_path

def save_plot(fig, folder: str, name: str, dpi: int = 150):
    filepath = os.path.join(folder, f"{name}.png")
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"Сохранено: {filepath}")

def print_section_header(title: str, char: str = '='):
    print(f"\n{char * 60}")
    print(f"  {title}")
    print(f"{char * 60}\n")