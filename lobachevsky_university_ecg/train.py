import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torchmetrics.classification import MulticlassF1Score, MulticlassPrecision, MulticlassRecall
from yolov8_1D import YOLOv8_1D
from dataset import ECGDataModule
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger


class YOLOv8Lightning(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = YOLOv8_1D()

        # Метрики
        self.val_f1 = MulticlassF1Score(num_classes=4, average='macro')
        self.val_precision = MulticlassPrecision(num_classes=4, average='macro')
        self.val_recall = MulticlassRecall(num_classes=4, average='macro')

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        output = self(x)  # (B, 5000, 4)
        loss = F.cross_entropy(output.reshape(-1, 4), y.reshape(-1))

        self.log("train/loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        output = self(x)
        val_loss = F.cross_entropy(output.reshape(-1, 4), y.reshape(-1))

        preds = torch.argmax(output, dim=-1)

        # обновляем метрики
        self.val_f1(preds.view(-1), y.view(-1))
        self.val_precision(preds.view(-1), y.view(-1))
        self.val_recall(preds.view(-1), y.view(-1))

        # логируем
        self.log("val/loss", val_loss, prog_bar=True)
        self.log("val/f1", self.val_f1, prog_bar=True)
        self.log("val/precision", self.val_precision, prog_bar=True)
        self.log("val/recall", self.val_recall, prog_bar=True)

        return val_loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)


if __name__ == "__main__":
    model = YOLOv8Lightning()
    data_module = ECGDataModule('ecg_dataset.npz', batch_size=4)
    data_module.setup()

    checkpoint = ModelCheckpoint(
        monitor="val/f1",   # теперь сохраняем по F1
        mode="max",
        save_top_k=1,
        filename="best-model-{epoch:02d}-{val_f1:.2f}"
    )

    logger = TensorBoardLogger("logs", name="yolo1d")

    trainer = pl.Trainer(
        max_epochs=30,
        devices=1,
        accelerator="cpu",
        callbacks=[checkpoint],
        logger=logger
    )

    trainer.fit(model, data_module)
