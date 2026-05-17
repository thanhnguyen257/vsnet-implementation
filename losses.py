import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.losses import DiceCELoss

device_type = "cuda" if torch.cuda.is_available() else "cpu"
device = torch.device(device_type)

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

    @torch.amp.autocast(enabled=True, device_type=device_type)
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

        gt_seg_float = gt_seg.unsqueeze(1).float() #unsqueeze to add channel dim: from (B, D, H, W) -> (B, 1, D, H, W)
        gt_deep2 = F.interpolate(
            gt_seg_float, 
            size=deep2.shape[2:], #size does not count batch
            mode='nearest'
        ).long() #get ground truth from deep 2 to same shape as original label

        gt_deep3 = F.interpolate(
            gt_seg_float,
            size=deep3.shape[2:],
            mode='nearest'
        ).long()

        loss_seg = self.seg_loss(seg_v, gt_seg.unsqueeze(1))

        loss_edge = self.edge_loss(seg_e, gt_edge.unsqueeze(1))

        loss_reg = self.reg_loss(torch.sigmoid(reg), gt_centerline)

        loss_deep2 = self.seg_loss(deep2, gt_deep2)

        loss_deep3 = self.seg_loss(deep3,gt_deep3)

        total_loss = (
            loss_seg
            + 1.0 * loss_edge
            + 1.0 * loss_reg
            + 0.1 * (loss_deep2 + loss_deep3) #set alpha, beta and lambda to 1, 1, 0.1 according to the paper
        )

        return total_loss

if __name__ == "__main__":

    print(f"Using device: {device}")

    # -------------------------------------------------
    # fake batch
    # -------------------------------------------------

    batch_size = 2
    torch.manual_seed(42)

    seg_v = torch.randn(
        batch_size,
        3,
        96,
        96,
        96,
        device=device,
        requires_grad=True,
    )

    reg = torch.randn(
        batch_size,
        1,
        96,
        96,
        96,
        device=device,
        requires_grad=True,
    )

    seg_e = torch.randn(
        batch_size,
        2,
        96,
        96,
        96,
        device=device,
        requires_grad=True,
    )

    deep2 = torch.randn(
        batch_size,
        3,
        48,
        48,
        48,
        device=device,
        requires_grad=True,
    )

    deep3 = torch.randn(
        batch_size,
        3,
        24,
        24,
        24,
        device=device,
        requires_grad=True,
    )

    # -------------------------------------------------
    # ground truth
    # -------------------------------------------------

    gt_seg = torch.randint(
        0,
        3,
        (batch_size, 96, 96, 96),
        device=device,
    )

    gt_edge = torch.randint(
        0,
        2,
        (batch_size, 96, 96, 96),
        device=device,
    )

    gt_centerline = torch.rand(
        batch_size,
        1,
        96,
        96,
        96,
        device=device,
    )

    # -------------------------------------------------
    # loss
    # -------------------------------------------------

    criterion = VSNetLoss().to(device)

    loss = criterion(
        seg_v,
        reg,
        seg_e,
        deep2,
        deep3,
        gt_seg,
        gt_edge,
        gt_centerline,
    )

    print("\n=== LOSS TEST ===")

    print(f"Loss value: {loss.item():.6f}")

    # -------------------------------------------------
    # backward test
    # -------------------------------------------------

    loss.backward()

    print("Backward pass: SUCCESS")

    print("\nAll tests passed.")