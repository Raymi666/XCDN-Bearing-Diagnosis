"""Convolutional XCDN and its shared-code control. Inputs: (batch, 2, 256)."""
import csv
import hashlib
from io import BytesIO
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent


def checkpoint(variant, fold):
    return ROOT / "checkpoints" / f"{variant}_fold{fold}.pth"


def configuration(variant, fold):
    with (ROOT / "final_models.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] == variant and int(row["fold"]) == fold:
                return row
    raise ValueError(f"Unknown run: {variant}, fold {fold}")


class Reverse(torch.autograd.Function):
    """Identity during inference. Reverse only the encoder-side gradient."""
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.alpha * grad, None


class Encoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1 = nn.Conv1d(2, 128, 5, padding=2)
        self.bn1 = nn.BatchNorm1d(128)
        self.conv2 = nn.Conv1d(128, 64, 3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(8192, width)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return self.fc(self.dropout(x).flatten(1))


class Decoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, 8192)
        self.deconv1 = nn.ConvTranspose1d(64, 128, 3, stride=2, padding=1, output_padding=1)
        self.bn1 = nn.BatchNorm1d(128)
        self.deconv2 = nn.ConvTranspose1d(128, 2, 5, padding=2)

    def forward(self, z):
        x = F.relu(self.fc(z)).reshape(-1, 64, 128)
        return self.deconv2(F.relu(self.bn1(self.deconv1(x))))


class RPMHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, z):
        return self.fc2(F.relu(self.fc1(z)))


class Classifier(nn.Module):
    def __init__(self, width, hidden, outputs):
        super().__init__()
        layers = []
        for units in hidden:
            layers.extend([nn.Linear(width, units), nn.ReLU(), nn.Dropout(0.3)])
            width = units
        self.net = nn.Sequential(*layers, nn.Linear(width, outputs))

    def forward(self, z):
        return self.net(z)


class XCDN(nn.Module):
    def __init__(self, width=16, shared=False, *, encoder=None, decoder=None):
        super().__init__()
        if width % 2 or width < 2:
            raise ValueError("Expected a positive even latent dimension")
        self.shared = shared
        self.encoder = encoder if encoder is not None else Encoder(width)
        self.decoder = decoder if decoder is not None else Decoder(width)
        size = width if shared else width // 2
        self.cause_clf = Classifier(size, [256, 128], 3)
        self.domain_reg = RPMHead(size)
        self.dom_disc = Classifier(size, [128], 4)

    def codes(self, x):
        z = self.encoder(x)
        return (z, z) if self.shared else z.chunk(2, dim=1)

    def forward(self, x, alpha=1.0, reconstruct=False):
        zc, zd = self.codes(x)
        fault = self.cause_clf(zc)
        speed = self.domain_reg(zd).squeeze(-1)
        adversary = self.dom_disc(Reverse.apply(zc, alpha))
        reconstruction = None
        if reconstruct:
            reconstruction = self.decoder(zc if self.shared else torch.cat([zc, zd], dim=1))
        return fault, speed, adversary, reconstruction


def load_model(path, variant, fold, *, refit=False):
    """Check the original checkpoint bytes before loading tensors on CPU."""
    row = configuration(variant, fold)
    payload = Path(path).read_bytes()
    if not refit and hashlib.sha256(payload).hexdigest() != row["checkpoint_sha256"]:
        raise ValueError(f"Expected the study checkpoint for {variant} fold {fold}")
    saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if saved["outer_fold_index"] != fold or saved.get("model_variant", "xcdn") != (
            "baseline_nosplit" if variant == "Shared" else "xcdn"):
        raise ValueError("Checkpoint fold or variant mismatch")
    model = XCDN(int(row["latent_dim"]), shared=(variant == "Shared"))
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.eval()
