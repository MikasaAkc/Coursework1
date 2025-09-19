import os
import numpy as np
from utils import load_record  # или откуда ты импортируешь load_record
from tqdm import tqdm

def prepare_all_records(data_dir, save_path='ecg_dataset.npz'):
    signals = []
    masks = []

    # Все файлы с .hea — список записей
    records = [f[:-4] for f in os.listdir(data_dir) if f.endswith('.hea')]
    records = sorted(records, key=lambda x: int(x))  # сортируем по номеру

    for record in tqdm(records):
        try:
            signal, mask = load_record(os.path.join(data_dir, record))
            signals.append(signal)
            masks.append(mask)
        except Exception as e:
            print(f"[!] Ошибка в {record}: {e}")

    signals = np.stack(signals)  # (N, 12, 5000)
    masks = np.stack(masks)      # (N, 5000)

    print(f"Сохраняем {signals.shape[0]} записей...")
    np.savez_compressed(save_path, signals=signals, masks=masks)
    
if __name__ == "__main__":
    prepare_all_records('lobachevsky_university_ecg/data')
