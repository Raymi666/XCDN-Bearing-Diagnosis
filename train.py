"""New two-stage fit with a selected configuration, not a replay of the random search."""
import argparse
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from bearing_data import load_data, standardize
from xcdn import Decoder, Encoder, XCDN, configuration

SEED = 1041


def reversal(epoch, total, gamma):
    p = epoch / max(total - 1, 1)
    return 2 / (1 + math.exp(-gamma * p)) - 1


def joint_loss(model, batch, cfg, alpha):
    x, y, speed, bins = batch
    fault, rpm, adv, recon = model(x, alpha, reconstruct=True)
    # The positive CE trains the adversary. Reverse changes its gradient only at z_c.
    return (float(cfg["lam_cause"]) * F.cross_entropy(fault, y)
            + float(cfg["lam_dom"]) * F.mse_loss(rpm, speed)
            + float(cfg["lam_adv"]) * F.cross_entropy(adv, bins)
            + float(cfg["lam_ae"]) * F.mse_loss(recon, x))


def fit(loader, cfg, shared, device):
    width = int(cfg["latent_dim"])
    encoder, decoder = Encoder(width).to(device), Decoder(width).to(device)
    ae = torch.nn.Sequential(encoder, decoder)
    opt = torch.optim.Adam(ae.parameters(), lr=float(cfg["lr_ae"]))
    for epoch in range(int(cfg["epochs_ae"])):
        total = 0.0
        for x, *_ in loader:
            x = x.to(device)
            opt.zero_grad()
            loss = F.mse_loss(ae(x), x)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        print(f"AE {epoch+1}: {total/len(loader.dataset):.6f}")

    model = XCDN(width, shared, encoder=encoder, decoder=decoder).to(device)
    # Freeze decoder parameters only: BN running statistics can still update.
    model.decoder.requires_grad_(False)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(cfg["lr_f2"]))
    epochs = int(cfg["epochs_f2"])
    for epoch in range(epochs):
        alpha = reversal(epoch, epochs, float(cfg["gamma"]))
        total = 0.0
        for batch in loader:
            opt.zero_grad()
            loss = joint_loss(model, [v.to(device) for v in batch], cfg, alpha)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            opt.step()
            total += loss.item() * len(batch[0])
        print(f"Joint {epoch+1}: {total/len(loader.dataset):.6f} (alpha={alpha:.4f})")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("windows.npz"))
    parser.add_argument("--fold", type=int, choices=range(4), default=0)
    parser.add_argument("--variant", choices=["XCDN", "Shared"], default="XCDN")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--out", type=Path, required=True, help="New checkpoint path")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file. Existing checkpoints are never overwritten.")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    cfg = configuration(args.variant, args.fold)
    raw, labels, dev, _ = load_data(args.data, args.fold)
    x, rpm, bins = standardize(raw, dev)
    dataset = TensorDataset(*(torch.from_numpy(a[dev]) for a in (x, labels, rpm, bins)))
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    shared = args.variant == "Shared"
    model = fit(loader, cfg, shared, args.device)
    with args.out.open("xb") as out:
        torch.save({"model_state_dict": model.cpu().state_dict(),
                    "outer_fold_index": args.fold, "fit_seed": SEED,
                    "model_variant": "baseline_nosplit" if shared else "xcdn"}, out)
    print(f"Saved a new fit to {args.out}")


if __name__ == "__main__":
    main()
