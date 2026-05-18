from __future__ import annotations

import os
import time
import random
import numpy as np

import torch

from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import VSNetDataset
from losses import VSNetLoss
from utils import dice_score
from vsnet import VSNet


SEED = 42


def seed_everything(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


class VSNetTrainer:

    def __init__(
        self,
        dataset_json='dataset/dataset.json',
        save_dir='checkpoints',
        epochs=500,
        batch_size=2,
        lr=1e-4,
        weight_decay=1e-5,
        num_workers=4,
        patch_size=(96, 96, 96),
        samples_per_volume=4,
        feature_size=12,
        use_amp=True,
        grad_clip=1.0,
    ):

        seed_everything(SEED)

        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )

        self.device_type = (
            'cuda'
            if torch.cuda.is_available()
            else 'cpu'
        )

        self.use_amp = use_amp
        self.grad_clip = grad_clip

        self.epochs = epochs
        self.save_dir = save_dir

        os.makedirs(save_dir, exist_ok=True)

        print(f'\nUsing device: {self.device}')

        # =========================================================
        # DATASET
        # =========================================================

        self.train_dataset = VSNetDataset(
            dataset_json=dataset_json,
            split='train',
            patch_size=patch_size,
            samples_per_volume=samples_per_volume,
        )

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
            drop_last=True,
        )

        # =========================================================
        # MODEL
        # =========================================================

        self.model = VSNet(
            img_size=96,
            in_channels=1,
            out_channels=3,
            feature_size=feature_size,
        ).to(self.device)

        # =========================================================
        # LOSS
        # =========================================================

        self.criterion = VSNetLoss()

        # =========================================================
        # OPTIMIZER
        # =========================================================

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

        # =========================================================
        # SCHEDULER
        # =========================================================

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=epochs,
        )

        # =========================================================
        # AMP
        # =========================================================

        self.scaler = torch.amp.GradScaler(
            enabled=self.use_amp
        )

        self.best_dice = 0.0

        print('\nInitialization Complete')
        print(f'Train Samples: {len(self.train_dataset)}')
        print(f'Batch Size: {batch_size}')
        print(f'AMP Enabled: {self.use_amp}')
        print(f'Workers: {num_workers}')

    # =============================================================
    # TRAIN ONE EPOCH
    # =============================================================

    def train_one_epoch(self, epoch):

        self.model.train()

        running_loss = 0.0

        epoch_start = time.time()

        pbar = tqdm(
            self.train_loader,
            desc=f'Train Epoch {epoch}'
        )

        for batch_idx, batch in enumerate(pbar):

            image, label, edge, centerline = batch

            image = image.to(
                self.device,
                non_blocking=True
            )

            label = label.to(
                self.device,
                non_blocking=True
            )

            edge = edge.to(
                self.device,
                non_blocking=True
            )

            centerline = centerline.to(
                self.device,
                non_blocking=True
            )

            self.optimizer.zero_grad(
                set_to_none=True
            )

            # =====================================================
            # FORWARD
            # =====================================================

            with torch.amp.autocast(
                device_type=self.device_type,
                enabled=self.use_amp
            ):

                seg_v, reg, seg_e, deep2, deep3 = self.model(image)

                loss = self.criterion(
                    seg_v,
                    reg,
                    seg_e,
                    deep2,
                    deep3,
                    label,
                    edge,
                    centerline,
                )

            # =====================================================
            # BACKWARD
            # =====================================================

            self.scaler.scale(loss).backward()

            # gradient clipping
            self.scaler.unscale_(self.optimizer)

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.grad_clip
            )

            self.scaler.step(self.optimizer)

            self.scaler.update()

            running_loss += loss.item()

            avg_loss = running_loss / (batch_idx + 1)

            # =====================================================
            # GPU MEMORY
            # =====================================================

            gpu_mem = 0

            if torch.cuda.is_available():
                gpu_mem = (
                    torch.cuda.memory_allocated() / 1024**3
                )

            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'gpu_mem_gb': f'{gpu_mem:.2f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
            })

        self.scheduler.step()

        # =========================================================
        # BENCHMARK
        # =========================================================

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        epoch_time = time.time() - epoch_start

        avg_loss = running_loss / len(self.train_loader)

        return avg_loss, epoch_time

    # =============================================================
    # VALIDATION
    # =============================================================

    @torch.no_grad()
    def validate(self):

        self.model.eval()

        dices_hv = []
        dices_pv = []

        val_loss = 0.0

        pbar = tqdm(
            self.train_loader,
            desc='Validation'
        )

        for batch in pbar:

            image, label, edge, centerline = batch

            image = image.to(
                self.device,
                non_blocking=True
            )

            label = label.to(
                self.device,
                non_blocking=True
            )

            edge = edge.to(
                self.device,
                non_blocking=True
            )

            centerline = centerline.to(
                self.device,
                non_blocking=True
            )

            with torch.amp.autocast(
                device_type=self.device_type,
                enabled=self.use_amp
            ):

                seg_v, reg, seg_e, deep2, deep3 = self.model(image)

                loss = self.criterion(
                    seg_v,
                    reg,
                    seg_e,
                    deep2,
                    deep3,
                    label,
                    edge,
                    centerline,
                )

            val_loss += loss.item()

            pred = torch.argmax(
                torch.softmax(seg_v, dim=1),
                dim=1
            )

            dice_hv = dice_score(
                pred,
                label,
                cls=1
            )

            dice_pv = dice_score(
                pred,
                label,
                cls=2
            )

            dices_hv.append(dice_hv.item())
            dices_pv.append(dice_pv.item())

        mean_hv = np.mean(dices_hv)
        mean_pv = np.mean(dices_pv)

        mean_dice = (
            mean_hv + mean_pv
        ) / 2.0

        val_loss /= len(self.train_loader)

        return {
            'loss': val_loss,
            'dice_hv': mean_hv,
            'dice_pv': mean_pv,
            'mean_dice': mean_dice,
        }

    # =============================================================
    # SAVE CHECKPOINT
    # =============================================================

    def save_checkpoint(
        self,
        epoch,
        metrics,
        is_best=False
    ):

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'best_dice': self.best_dice,
            'metrics': metrics,
        }

        latest_path = os.path.join(
            self.save_dir,
            'latest.pt'
        )

        torch.save(
            checkpoint,
            latest_path
        )

        if is_best:

            best_path = os.path.join(
                self.save_dir,
                'best_model.pt'
            )

            torch.save(
                checkpoint,
                best_path
            )

            print('\nSaved Best Model')

    # =============================================================
    # TRAIN LOOP
    # =============================================================

    def fit(self):

        print('\nStart Training\n')

        for epoch in range(1, self.epochs + 1):

            # =====================================================
            # TRAIN
            # =====================================================

            train_loss, epoch_time = self.train_one_epoch(epoch)

            # =====================================================
            # VALIDATE
            # =====================================================

            metrics = self.validate()

            # =====================================================
            # PRINT
            # =====================================================

            print('\n' + '=' * 60)

            print(f'Epoch: {epoch}/{self.epochs}')

            print(f'Train Loss: {train_loss:.4f}')

            print(f'Val Loss: {metrics["loss"]:.4f}')

            print(f'HV Dice: {metrics["dice_hv"]:.4f}')

            print(f'PV Dice: {metrics["dice_pv"]:.4f}')

            print(f'Mean Dice: {metrics["mean_dice"]:.4f}')

            print(f'Epoch Time: {epoch_time:.2f}s')

            print('=' * 60)

            # =====================================================
            # SAVE
            # =====================================================

            is_best = False

            if metrics['mean_dice'] > self.best_dice:

                self.best_dice = metrics['mean_dice']

                is_best = True

            self.save_checkpoint(
                epoch=epoch,
                metrics=metrics,
                is_best=is_best
            )

        print('\nTraining Finished')


# =============================================================
# MAIN
# =============================================================

def main():

    trainer = VSNetTrainer(
        dataset_json='dataset/dataset.json',
        save_dir='checkpoints',
        epochs=500,
        batch_size=2,
        lr=1e-4,
        weight_decay=1e-5,
        num_workers=4,
        patch_size=(96, 96, 96),
        samples_per_volume=4,
        feature_size=12,
        use_amp=True,
        grad_clip=1.0,
    )

    trainer.fit()


if __name__ == '__main__':

    main()