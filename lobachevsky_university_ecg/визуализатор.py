import numpy as np
import torch
import matplotlib.pyplot as plt
from dataset import ECGDataModule
from yolov8_1D import YOLOv8_1D
from train import YOLOv8Lightning

# === 1. Загрузим модель с чекпойнта ===
checkpoint_path = "logs/yolo1d/version_0/checkpoints/best-model-epoch=20-val_loss=0.00.ckpt"
model = YOLOv8Lightning.load_from_checkpoint(checkpoint_path)
model.eval()

# === 2. Загрузим данные ===
data_module = ECGDataModule('ecg_dataset.npz', batch_size=1)
data_module.setup()
example_batch = next(iter(data_module.val_dataloader()))
x, y = example_batch  # (1, 12, 5000), (1, 5000)
x, y = x[0], y[0]

# === 3. Получим предсказания ===
with torch.no_grad():
    logits = model(x.unsqueeze(0))  # (1, 5000, 4)
    preds = torch.argmax(logits, dim=-1)[0]  # (5000,)

# === 4. Визуализация ===
def plot_ecg_segmentation(ecg, true_mask, pred_mask, lead=1):
    colors = ['cyan', 'red', 'orange', 'lightgray']
    labels = ['P', 'QRS', 'T', 'Фон']
    time = np.arange(ecg.shape[1])

    fig, axs = plt.subplots(3, 1, figsize=(20, 6), sharex=True)

    axs[0].plot(time, ecg[lead], color='black', linewidth=1)
    axs[0].set_title("Сигнал ЭКГ (отведение II)")
    
    axs[1].imshow(true_mask[None, :], aspect="auto", cmap='Accent', extent=[0, 5000, 0, 1])
    axs[1].set_title("Истинная разметка")
    axs[1].set_yticks([])

    axs[2].imshow(pred_mask[None, :], aspect="auto", cmap='Accent', extent=[0, 5000, 0, 1])
    axs[2].set_title("Предсказанная разметка")
    axs[2].set_yticks([])

    plt.tight_layout()
    plt.show()

plot_ecg_segmentation(x.numpy(), y.numpy(), preds.numpy()) 