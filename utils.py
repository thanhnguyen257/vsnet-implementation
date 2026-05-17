# def dice_score(pred, target, cls):

#     pred = (pred == cls).float()
#     target = (target == cls).float()

#     intersection = (pred * target).sum()

#     dice = (
#         2.0 * intersection + 1e-5
#     ) / (
#         pred.sum() + target.sum() + 1e-5
#     )

#     return dice.item()

import torch

def dice_score(
    pred,
    target,
    cls,
    eps=1e-5,
):

    pred = (pred == cls).float()
    target = (target == cls).float()

    dims = tuple(range(1, pred.ndim))

    intersection = torch.sum(
        pred * target,
        dim=dims
    )

    union = (
        torch.sum(pred, dim=dims)
        + torch.sum(target, dim=dims)
    )

    dice = (
        2.0 * intersection + eps
    ) / (
        union + eps
    )

    return dice.mean()


if __name__ == '__main__':

    # =====================================================
    # Example 1: Perfect prediction
    # Shape: [B, H, W]
    # =====================================================

    pred = torch.tensor([
        [
            [0, 1, 1],
            [0, 2, 2],
        ],
        [
            [0, 1, 0],
            [2, 2, 2],
        ]
    ])

    target = torch.tensor([
        [
            [0, 1, 1],
            [0, 2, 2],
        ],
        [
            [0, 1, 0],
            [2, 2, 2],
        ]
    ])

    dice_cls1 = dice_score(pred, target, cls=1)
    dice_cls2 = dice_score(pred, target, cls=2)

    print('=== Perfect Prediction ===')
    print(f'Class 1 Dice: {dice_cls1.item():.4f}')
    print(f'Class 2 Dice: {dice_cls2.item():.4f}')

    # =====================================================
    # Example 2: Imperfect prediction
    # =====================================================

    pred = torch.tensor([
        [
            [0, 1, 0],
            [0, 2, 1],
        ],
        [
            [0, 0, 0],
            [2, 1, 2],
        ]
    ])

    target = torch.tensor([
        [
            [0, 1, 1],
            [0, 2, 2],
        ],
        [
            [0, 1, 0],
            [2, 2, 2],
        ]
    ])

    dice_cls1 = dice_score(pred, target, cls=1)
    dice_cls2 = dice_score(pred, target, cls=2)

    print('\n=== Imperfect Prediction ===')
    print(f'Class 1 Dice: {dice_cls1.item():.4f}')
    print(f'Class 2 Dice: {dice_cls2.item():.4f}')

    # =====================================================
    # Example 3: Empty class
    # =====================================================

    pred = torch.zeros((2, 3, 3), dtype=torch.long)

    target = torch.zeros((2, 3, 3), dtype=torch.long)

    dice_cls1 = dice_score(pred, target, cls=1)

    print('\n=== Empty Class ===')
    print(f'Class 1 Dice: {dice_cls1.item():.4f}')