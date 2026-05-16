import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.losses import DiceCELoss


class VSNetLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.seg_loss = DiceCELoss(
            to_onehot_y=True,
            softmax=True,
        ) #diceCE = dice + cross-entropy loss

        self.edge_loss = DiceCELoss(
            to_onehot_y=True,
            softmax=True,
        )

        self.reg_loss = nn.MSELoss()

    def forward(
        self,
        seg_v,
        reg,
        seg_e,
        deep2,
        deep3,
        gt_seg,
        gt_edge,
        gt_centerline,
    ):

        gt_deep2 = F.interpolate(
            gt_seg.float().unsqueeze(1), #unsqueeze to add channel dim: from (B, D, H, W) -> (B, 1, D, H, W)
            size=deep2.shape[2:], #size does not count batch
            mode='nearest'
        ).squeeze(1).long() #get ground truth from deep 2 to same shape as original label

        gt_deep3 = F.interpolate(
            gt_seg.float().unsqueeze(1),
            size=deep3.shape[2:],
            mode='nearest'
        ).squeeze(1).long()

        loss_seg = self.seg_loss(seg_v, gt_seg.unsqueeze(1))

        loss_edge = self.edge_loss(seg_e, gt_edge.unsqueeze(1))

        loss_reg = self.reg_loss(
            torch.sigmoid(reg),
            gt_centerline
        )

        loss_deep2 = self.seg_loss(
            deep2,
            gt_deep2.unsqueeze(1)
        )

        loss_deep3 = self.seg_loss(
            deep3,
            gt_deep3.unsqueeze(1)
        )

        # total = (
        #     loss_seg
        #     + 0.5 * loss_edge
        #     + 0.2 * loss_reg
        #     + 0.3 * loss_deep2
        #     + 0.3 * loss_deep3
        # )

        total = (
            loss_seg
            + 1.0 * loss_edge
            + 1.0 * loss_reg
            + 0.1 * (loss_deep2 + loss_deep3) ##set alpha, beta and lambda to 1, 1, 0.1 according to the paper
        )

        return total