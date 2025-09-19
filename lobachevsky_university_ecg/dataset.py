import numpy as np 
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl

class ECGDataset(Dataset):
    def __init__(self, signals, masks):
        self.signals = signals
        self.masks = masks

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        x = self.signals[idx]        # (12, 5000)
        y = self.masks[idx]          # (5000,)
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)

class ECGDataModule(pl.LightningDataModule):
    def __init__(self, npz_path='ecg_dataset.npz', batch_size=8):
        super().__init__()
        self.npz_path = npz_path
        self.batch_size = batch_size

    def setup(self, stage=None):
        data = np.load(self.npz_path)
        signals = data['signals']
        masks = data['masks']

        # Разделим на train / val (например 80/20)
        N = len(signals)
        split = int(0.8 * N)
        self.train_ds = ECGDataset(signals[:split], masks[:split])
        self.val_ds = ECGDataset(signals[split:], masks[split:])

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size)
    



data_module = ECGDataModule('ecg_dataset.npz', batch_size=4)
data_module.setup()