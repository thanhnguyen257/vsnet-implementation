def dice_score(pred, target, cls):

    pred = (pred == cls).float()
    target = (target == cls).float()

    intersection = (pred * target).sum()

    dice = (
        2.0 * intersection + 1e-5
    ) / (
        pred.sum() + target.sum() + 1e-5
    )

    return dice.item()