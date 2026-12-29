"""Small residual CNN for native-resolution CIFAR-10 inputs."""
import torch
from torch import nn
from torch.nn import functional as F


class Stage(nn.Module):
    def __init__(self, n_in, width):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(n_in, width, 3, padding=1, bias=False),
            nn.MaxPool2d(2), nn.BatchNorm2d(width), nn.GELU())
        self.residual = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width), nn.GELU())

    def forward(self, x):
        x = self.down(x)
        return x + self.residual(x)


class CompactNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=1, bias=False)
        self.stem.requires_grad_(False)
        self.body = nn.Sequential(
            nn.GELU(), Stage(24, 64), Stage(64, 192), Stage(192, 320),
            nn.AvgPool2d(4), nn.Flatten(), nn.BatchNorm1d(320),
            nn.Linear(320, 10, bias=False))

    @torch.no_grad()
    def fit_stem(self, sample):
        # Estimate a 12 x 12 patch covariance using training samples only.
        patches = sample.unfold(2, 2, 1).unfold(3, 2, 1)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 12).float()
        patches -= patches.mean(0)
        eig, vec = torch.linalg.eigh((patches.T @ patches / len(patches)).cpu())
        filters = (vec.T / (eig.clamp_min(0)[:, None] + 0.04).sqrt()).reshape(12, 3, 2, 2)
        self.stem.weight.copy_(torch.cat([filters, -filters]))

    def forward(self, x):
        return self.body(self.stem(x))


def jitter(x, mask_size):
    """Independent reflected crop, horizontal flip and optional cutout per image."""
    n = len(x)
    pos = torch.arange(32, device=x.device)
    rand = torch.randint(9, (2, n, 1, 1), device=x.device)
    rows = pos[None, :, None] + rand[0]
    flips = torch.rand((n, 1, 1), device=x.device) < 0.5
    cols = torch.where(flips, 31 - pos, pos) + rand[1]
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    result = padded[torch.arange(n, device=x.device)[:, None, None], rows, cols]
    if mask_size:
        center = torch.randint(32, (2, n, 1, 1), device=x.device)
        mask = ((pos[None, :, None] - center[0]).abs() <= mask_size // 2)
        mask = mask & ((pos - center[1]).abs() <= mask_size // 2)
        result.masked_fill_(mask[..., None], 0)
    return result.permute(0, 3, 1, 2)


@torch.inference_mode()
def scores(model, x, tta=False):
    logits = model(x).float()
    if tta:
        logits = (logits + model(x.flip(3)).float()) / 2
    return logits
