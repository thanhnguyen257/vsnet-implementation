import numpy as np
from tqdm import tqdm

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from dataset import VSNetDataset
from losses import VSNetLoss
from utils import dice_score
from vsnet import VSNet

__all__ = ["VSNet"]

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_dataset = VSNetDataset(
    dataset_json='dataset/dataset.json',
    split='train',
    patch_size=(96,96,96),
)


train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=2,
    pin_memory=True,
)


model = VSNet(
    img_size=96,
    in_channels=1,
    out_channels=3,
    feature_size=12,
).to(device)


criterion = VSNetLoss()


optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-5,
)


scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=500,
)


best_dice = 0


for epoch in range(10):

    model.train()

    running_loss = 0

    pbar = tqdm(train_loader)

    for image, label, edge, centerline in pbar:

        image = image.to(device)
        label = label.to(device)
        edge = edge.to(device)
        centerline = centerline.to(device)

        outputs = model(image)

        seg_v, reg, seg_e, deep2, deep3 = outputs

        loss = criterion(
            seg_v,
            reg,
            seg_e,
            deep2,
            deep3,
            label,
            edge,
            centerline,
        )

        optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        running_loss += loss.item()

        pbar.set_description(
            f'Epoch {epoch} Loss {loss.item():.4f}'
        )

    scheduler.step()

    avg_loss = running_loss / len(train_loader)

    print(f'\nEpoch {epoch}')
    print(f'Average Loss: {avg_loss:.4f}')

    torch.save(
        {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        },
        'latest.pt'
    )

    model.eval()

    dices = []

    with torch.no_grad():

        for image, label, _, _ in train_loader:

            image = image.to(device)
            label = label.to(device)

            seg_v, _, _, _, _ = model(image)

            pred = torch.softmax(seg_v, dim=1)
            pred = torch.argmax(pred, dim=1)

            dice_hv = dice_score(pred, label, 1)
            dice_pv = dice_score(pred, label, 2)

            dice = (dice_hv + dice_pv) / 2

            dices.append(dice)

    mean_dice = np.mean(dices)

    print(f'Dice: {mean_dice:.4f}')

    if mean_dice > best_dice:

        best_dice = mean_dice

        torch.save(
            model.state_dict(),
            'best_model.pt'
        )

        print('Saved Best Model')