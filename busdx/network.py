"""A small ImageNet network, fine-tuned on a square cut out around each lesion."""

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

SIZE = 160


def cut_out(image, mask, margin=0.35, size=SIZE):
    """Square around the lesion with some of its surroundings. Outside the picture stays black."""
    ys, xs = np.nonzero(mask)
    half = (0.5 + margin) * max(np.ptp(ys) + 1, np.ptp(xs) + 1)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    box = tuple(round(v) for v in (cx - half, cy - half, cx + half, cy + half))
    crop = Image.fromarray((image * 255).astype(np.uint8)).crop(box).resize((size, size), Image.BILINEAR)
    return np.array(crop, dtype=np.uint8)


def prepare(x, device):
    x = x.to(device, non_blocking=True).float()[:, None] / 255
    return (x.expand(-1, 3, -1, -1) - 0.45) / 0.225


def augment(x, gen):
    """Left-right flips, small shifts and zooms, brightness and contrast. No upside-down: depth has a meaning."""
    n = len(x)
    rand = lambda low, high: (low + (high - low) * torch.rand(n, generator=gen)).to(x.device)  # noqa: E731
    flip, zoom = torch.sign(rand(-1, 1) + 1e-9), rand(0.85, 1.15)
    zero = torch.zeros_like(zoom)
    grid = torch.stack([torch.stack([flip * zoom, zero, rand(-0.1, 0.1)], 1),
                        torch.stack([zero, zoom, rand(-0.1, 0.1)], 1)], 1)  # fmt: skip
    x = nn.functional.grid_sample(x, nn.functional.affine_grid(grid, x.shape, align_corners=False), align_corners=False)
    return x * rand(0.75, 1.25)[:, None, None, None] + rand(-0.25, 0.25)[:, None, None, None]


def build(pretrained=True):
    net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, 1))
    return net


@torch.no_grad()
def predict(net, crops, batch_size=64):
    """Log-odds of cancer, averaged over the cut-out and its mirror image."""
    net.eval()
    device = next(net.parameters()).device
    out = []
    for b in crops.split(batch_size):
        x = prepare(b, device)
        out.append((net(x) + net(x.flip(-1)))[:, 0].cpu() / 2)
    return torch.cat(out).numpy()


def fit(train, y_train, epochs=12, lr=3e-4, batch_size=32, seed=0, pretrained=True, log=print):
    """Train for a fixed number of epochs.

    There is no picking of the best epoch: that would need the held-out patients and make their scores too good.
    """
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = build(pretrained).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    batches = max(1, len(train) // batch_size)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * batches, pct_start=0.2)
    target = torch.as_tensor(np.asarray(y_train), dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        net.train()
        total = 0.0
        for idx in torch.randperm(len(train), generator=gen)[: batches * batch_size].split(batch_size):
            opt.zero_grad()
            guess = net(augment(prepare(train[idx], device), gen))[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(guess, target[idx].to(device))
            loss.backward()
            opt.step()
            plan.step()
            total += loss.item() / batches
        log(f"  epoch {epoch:2d}  loss {total:.3f}")
    return net
