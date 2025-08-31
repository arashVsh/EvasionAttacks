#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, random, json, argparse
from typing import List, Tuple
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Optional: C&W / JSMA / DeepFool
try:
    import torchattacks as ta
    HAS_TA = True
except Exception:
    HAS_TA = False
    print("[INFO] 'torchattacks' not found. For C&W/JSMA/DeepFool, install via: pip install torchattacks")
    print("       (FGSM/PGD/IFGSM will still run.)")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 1337
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

# ---------------------------
# Simple MNIST CNN
# ---------------------------
class SmallMNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout2d(0.25)
        self.fc1 = nn.Linear(9216, 128)
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)
    def forward(self, x):
        x = F.relu(self.conv1(x)); x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2); x = self.dropout1(x)
        x = torch.flatten(x, 1); x = F.relu(self.fc1(x))
        x = self.dropout2(x); x = self.fc2(x); return x

def train_if_needed(model, train_loader, test_loader, ckpt_path="mnist_cnn.pth", epochs=3):
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        model.to(DEVICE).eval()
        print(f"[INFO] Loaded model from {ckpt_path}")
        return
    print(f"[INFO] Training a small CNN on MNIST ({epochs} epochs)...")
    model.to(DEVICE); opt = optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(1, epochs + 1):
        model.train(); total = correct = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(); out = model(x); loss = F.cross_entropy(out, y)
            loss.backward(); opt.step()
            with torch.no_grad():
                pred = out.argmax(1); correct += (pred == y).sum().item(); total += y.size(0)
        model.eval(); t_total = t_correct = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                pred = model(x).argmax(1); t_correct += (pred == y).sum().item(); t_total += y.size(0)
        print(f"  Epoch {ep}/{epochs} - train acc: {100*correct/total:.2f}%   test acc: {100*t_correct/t_total:.2f}%")
    torch.save(model.state_dict(), ckpt_path); print(f"[INFO] Saved trained model to {ckpt_path}"); model.eval()

# -------------------
def softmax_probs(logits): return F.softmax(logits, dim=1)
def predict(model, x):
    with torch.no_grad():
        probs = softmax_probs(model(x))
        conf, pred = probs.max(dim=1)
        return pred.item(), conf.item(), probs.squeeze().cpu().numpy()

def logits(model, x):
    with torch.no_grad(): return model(x)

def logit_margin(model, x, true_label: int) -> float:
    z = logits(model, x)  # (1,10)
    y = true_label
    z_y = z[0, y].item()
    z_not_y = torch.cat([z[0, :y], z[0, y+1:]])
    return z_y - torch.max(z_not_y).item()  # smaller => more borderline

def nearest_nontrue_class(model, x, true_cls: int) -> int:
    with torch.no_grad():
        z = model(x).clone()
        z[0, true_cls] = float("-inf")
        return int(torch.argmax(z, dim=1).item())

# -------------------
def save_triptych(x0, x_adv, attack_name, eps_budget, out_dir="Images", suffix=""):
    os.makedirs(out_dir, exist_ok=True)
    x0_np = x0.detach().cpu().squeeze().numpy()
    xadv_np = x_adv.detach().cpu().squeeze().numpy()
    noise = xadv_np - x0_np
    linf = float(np.max(np.abs(noise))); l2 = float(np.sqrt(np.sum(noise**2)))
    print(f"[{attack_name}{suffix}] PERTURBATION: Linf={linf:.5f} (budget {eps_budget}), L2={l2:.5f}")
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    axes[0].imshow(x0_np, cmap='gray', vmin=0, vmax=1); axes[0].set_title("Original"); axes[0].axis('off')
    axes[1].imshow(noise, cmap='gray', vmin=-eps_budget, vmax=+eps_budget); axes[1].set_title("Cumulative Noise"); axes[1].axis('off')
    axes[2].imshow(xadv_np, cmap='gray', vmin=0, vmax=1); axes[2].set_title("Final Perturbed"); axes[2].axis('off')
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"{attack_name}{suffix}.png")
    plt.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[{attack_name}{suffix}] Saved {out_path}")

# ------------------------------
# Untargeted attacks
# ------------------------------
@torch.no_grad()
def _project_linf_local(x_adv, x_orig, eps):  # per-attack local projection
    return torch.clamp(x_adv, x_orig - eps, x_orig + eps)

def fgsm_untargeted(model, x, y_true, eps=0.3):
    # FGSM (untargeted): ascend loss => x + eps * sign(∂L/∂x)
    x = x.clone().detach().to(DEVICE).requires_grad_(True)
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y_true)
    loss.backward()
    grad = x.grad.detach().sign()
    return torch.clamp(x + eps * grad, 0.0, 1.0).detach()

def pgd_untargeted(model, x, y_true, eps=0.3, alpha=0.01, steps=40, random_start=True, early_stop=True):
    x = x.clone().detach().to(DEVICE)
    x_adv = torch.clamp(x + torch.empty_like(x).uniform_(-eps, eps), 0, 1) if random_start else x.clone()
    x_adv.requires_grad_(True)
    for _ in range(steps):
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x_adv), y_true)  # maximize this
        loss.backward()
        grad = x_adv.grad.detach().sign()
        x_adv = x_adv.detach() + alpha * grad
        x_adv = _project_linf_local(x_adv, x, eps).clamp(0.0, 1.0)
        x_adv.requires_grad_(True)
        if early_stop:
            pred, _, _ = predict(model, x_adv)
            if pred != y_true.item():
                return x_adv.detach()
    return x_adv.detach()

import math

def _artanh(u, eps=1e-6):
    u = torch.clamp(u, -1 + eps, 1 - eps)
    return 0.5 * (torch.log1p(u) - torch.log1p(-u))

def lbfgs_attack_untargeted(
    model,
    x0,
    y_true,
    c_list=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0),  # trade-off weights to try (larger = push misclass harder)
    max_iter=100,
    tol=1e-7,
):
    """
    Minimize:  ||x - x0||_2^2 + c * CE(model(x), y_true)
    subject to x in [0,1] via tanh reparameterization: x = (tanh(w)+1)/2.
    Returns (x_adv, info_dict) on success, or (None, None) if not misclassified for all c.
    """
    x0 = x0.detach().to(DEVICE)
    y_true = y_true.detach().to(DEVICE)

    # Reparameterize to enforce box constraints smoothly:
    # x = (tanh(w) + 1) / 2, so w = artanh(2x-1)
    w0 = _artanh(2*x0 - 1)
    best = None
    best_l2 = float("inf")
    best_info = None

    for c in c_list:
        w = w0.clone().detach().requires_grad_(True)
        opt = torch.optim.LBFGS([w], lr=1.0, max_iter=max_iter, tolerance_grad=tol, tolerance_change=tol, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(set_to_none=True)
            x = 0.5 * (torch.tanh(w) + 1.0)
            logits = model(x)
            ce = F.cross_entropy(logits, y_true)
            l2 = torch.sum((x - x0)**2)
            loss = l2 + c * ce
            loss.backward()
            return loss

        try:
            opt.step(closure)
        except RuntimeError:
            # Sometimes LBFGS line-search can fail on flat regions; skip this c.
            continue

        with torch.no_grad():
            x_adv = 0.5 * (torch.tanh(w) + 1.0)
            pred, conf, _ = predict(model, x_adv)
            if pred != y_true.item():
                l2 = torch.sqrt(torch.sum((x_adv - x0)**2)).item()
                if l2 < best_l2:
                    best = x_adv.detach()
                    best_l2 = l2
                    best_info = {"c": c, "max_iter": max_iter, "pred": pred, "conf": conf, "l2": best_l2,
                                 "linf": float((x_adv - x0).abs().max().item())}

    if best is not None:
        return best, best_info
    return None, None


def ifgsm_untargeted(model, x, y_true, eps=0.3, alpha=0.01, steps=40, early_stop=True):
    return pgd_untargeted(model, x, y_true, eps=eps, alpha=alpha, steps=steps, random_start=False, early_stop=early_stop)

# -------------------
# Try one attack on one image (returns success + info)
# -------------------
def run_attack_on_image_untargeted(model, x0, true_cls: int, name: str, eps_budgets: List[float], img_suffix: str):
    y_true = torch.tensor([true_cls], dtype=torch.long, device=DEVICE)

    for eps in eps_budgets:
        if name == "FGSM":
            grid = [ {"eps": e} for e in [min(eps, v) for v in (0.02, 0.04, 0.06, eps)] ]
            for p in grid:
                x_adv = fgsm_untargeted(model, x0, y_true, **p)
                pred, conf, _ = predict(model, x_adv)
                print(f"[{name} ε={eps:.3f}] pred={pred}, conf={conf:.4f}, params={p}")
                if pred != true_cls:
                    save_triptych(x0, x_adv, f"{name}", eps, suffix=img_suffix)
                    print(f"[{name}] SUCCESS on {img_suffix} -> pred={pred}, conf={conf:.4f}")
                    return True, {"params": p, "pred": pred, "conf": conf}
            # do not save failures
        elif name == "LBFGS":
            x_adv, meta = lbfgs_attack_untargeted(model, x0, y_true)
            if x_adv is not None:
                pred, conf, _ = predict(model, x_adv)
                # Use the effective Linf only for visualization scaling
                eff_eps = float((x_adv - x0).abs().max().item())
                save_triptych(x0, x_adv, f"{name}", eff_eps, suffix=img_suffix)
                print(f"[{name}] SUCCESS on {img_suffix} -> pred={pred}, conf={conf:.4f} | "
                      f"params={{'c': {meta['c']}, 'max_iter': {meta['max_iter']}}}, "
                      f"L2={meta['l2']:.5f}, Linf={meta['linf']:.5f}")
                return True, {"params": {"c": meta["c"], "max_iter": meta["max_iter"]},
                              "pred": pred, "conf": conf}


        elif name == "PGD":
            grid = [ {"eps": eps, "alpha": a, "steps": s, "random_start": True}
                     for a in [max(0.002, 0.05*eps), max(0.004, 0.1*eps)]
                     for s in [60, 100, 140] ]
            for p in grid:
                x_adv = pgd_untargeted(model, x0, y_true, **p, early_stop=True)
                pred, conf, _ = predict(model, x_adv)
                print(f"[{name} ε={eps:.3f}] pred={pred}, conf={conf:.4f}, params={p}")
                if pred != true_cls:
                    save_triptych(x0, x_adv, f"{name}", eps, suffix=img_suffix)
                    print(f"[{name}] SUCCESS on {img_suffix} -> pred={pred}, conf={conf:.4f}")
                    return True, {"params": p, "pred": pred, "conf": conf}

        elif name == "IFGSM":
            grid = [ {"eps": eps, "alpha": a, "steps": s}
                     for a in [max(0.002, 0.05*eps)]
                     for s in [80, 120, 160] ]
            for p in grid:
                x_adv = ifgsm_untargeted(model, x0, y_true, **p, early_stop=True)
                pred, conf, _ = predict(model, x_adv)
                print(f"[{name} ε={eps:.3f}] pred={pred}, conf={conf:.4f}, params={p}")
                if pred != true_cls:
                    save_triptych(x0, x_adv, f"{name}", eps, suffix=img_suffix)
                    print(f"[{name}] SUCCESS on {img_suffix} -> pred={pred}, conf={conf:.4f}")
                    return True, {"params": p, "pred": pred, "conf": conf}

        elif name == "CW":
            if not HAS_TA:
                print("[CW] torchattacks not installed."); return False, {}
            grid = [
                {"c": c, "kappa": k, "steps": s, "lr": lr}
                for c in [0.1, 0.5, 1.0, 5.0]
                for k in [0, 2]
                for (s, lr) in [(1000, 0.01)]
            ]
            for p in grid:
                atk = ta.CW(model, **p)              # untargeted by default (uses y_true)
                x_adv = atk(x0, torch.tensor([true_cls], device=DEVICE))
                pred, conf, _ = predict(model, x_adv)
                print(f"[{name}] pred={pred}, conf={conf:.4f}, params={p}")
                if pred != true_cls:
                    # use effective eps only for visualization scale
                    eff_eps = float((x_adv - x0).abs().max().item())
                    save_triptych(x0, x_adv, f"{name}", eff_eps, suffix=img_suffix)
                    print(f"[{name}] SUCCESS on {img_suffix} -> pred={pred}, conf={conf:.4f}")
                    return True, {"params": p, "pred": pred, "conf": conf}

        elif name == "DeepFool":
            if not HAS_TA:
                print("[DeepFool] torchattacks not installed."); return False, {}
            grid = [ {"steps": s, "overshoot": o} for s in [30, 50] for o in [0.01, 0.02] ]
            for p in grid:
                atk = ta.DeepFool(model, **p)
                x_adv = atk(x0, torch.tensor([true_cls], device=DEVICE))
                pred, conf, _ = predict(model, x_adv)
                print(f"[{name}] pred={pred}, conf={conf:.4f}, params={p}")
                if pred != true_cls:
                    eff_eps = float((x_adv - x0).abs().max().item())
                    save_triptych(x0, x_adv, f"{name}", eff_eps, suffix=img_suffix)
                    print(f"[{name}] SUCCESS on {img_suffix} -> pred={pred}, conf={conf:.4f}")
                    return True, {"params": p, "pred": pred, "conf": conf}

        elif name == "JSMA":
            if not HAS_TA:
                print("[JSMA] torchattacks not installed."); return False, {}
            # JSMA is inherently targeted; pick the closest non-true class,
            # but we still judge success UNTARGETED (any wrong label counts).
            tgt = nearest_nontrue_class(model, x0, true_cls)
            grid = [ {"theta": 1.0, "gamma": g} for g in [0.02, 0.05, 0.08] ]
            for p in grid:
                atk = ta.JSMA(model, **p)
                x_adv = atk(x0, torch.tensor([tgt], device=DEVICE))
                pred, conf, _ = predict(model, x_adv)
                print(f"[{name}→{tgt}] pred={pred}, conf={conf:.4f}, params={p}")
                if pred != true_cls:
                    eff_eps = float((x_adv - x0).abs().max().item())
                    save_triptych(x0, x_adv, f"{name}", eff_eps, suffix=img_suffix)
                    print(f"[{name}] SUCCESS on {img_suffix} -> pred={pred}, conf={conf:.4f}")
                    return True, {"params": {**p, "auto_target": tgt}, "pred": pred, "conf": conf}

        else:
            raise ValueError(f"Unknown attack: {name}")

    return False, {}

# -------------------
# Candidate selection
# -------------------
def pick_borderline_samples(model, test_ds, source_cls: int, topk: int = 20) -> List[Tuple[int, float]]:
    """Return list of (index, margin) for correctly-classified 'source_cls', sorted by ascending margin."""
    cand = []
    for i, (img, y) in enumerate(test_ds):
        if y != source_cls: continue
        x = img.unsqueeze(0).to(DEVICE)
        pred, conf, _ = predict(model, x)
        if pred == source_cls:
            m = logit_margin(model, x, source_cls)
            cand.append((i, m))
    cand.sort(key=lambda t: t[1])  # smallest margin first (most borderline)
    return cand[:topk] if topk > 0 else cand

# -------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=int, default=5, help="source class to attack")
    ap.add_argument("--eps", type=float, nargs="+", default=[0.03, 0.06, 0.08, 0.10], help="Linf budgets to try (for FGSM/PGD/IFGSM)")
    ap.add_argument("--topk", type=int, default=60, help="how many most-borderline source samples to consider")
    args = ap.parse_args()

    transform = transforms.ToTensor()
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_ds  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False)

    model = SmallMNISTCNN()
    train_if_needed(model, train_loader, test_loader, ckpt_path="mnist_cnn.pth", epochs=3)
    model.eval()

    print(f"[INFO] Searching borderline samples for source={args.source} ...")
    candidates = pick_borderline_samples(model, test_ds, args.source, topk=args.topk)
    if not candidates:
        print("[ERROR] No correctly-classified samples found for the source class."); return
    print(f"[INFO] Found {len(candidates)} borderline candidates (smallest margins first).")

    attacks = ["FGSM", "PGD", "CW", "DeepFool", "IFGSM", "JSMA"]

    results = {name: {"success": False, "index": None, "info": None} for name in attacks}

    # For each attack, try images until that attack succeeds; then never repeat that attack.
    for name in attacks:
        print(f"\n=== {name}: searching for any image that yields misclassification (untargeted) ===")
        for rank, (idx, margin) in enumerate(candidates, 1):
            img, y = test_ds[idx]
            if y != args.source: continue
            x0 = img.unsqueeze(0).to(DEVICE)
            pred0, conf0, _ = predict(model, x0)
            if pred0 != args.source:  # must be correctly classified
                continue

            print(f"[{name}] Candidate #{rank}/{len(candidates)} | index={idx} | margin={margin:.5f} | base={pred0}({conf0:.4f})")
            ok, info = run_attack_on_image_untargeted(model, x0, args.source, name, args.eps, img_suffix=f"_idx{idx}")
            if ok:
                results[name] = {"success": True, "index": idx, "info": info}
                break
        if not results[name]["success"]:
            print(f"[{name}] No success across {len(candidates)} images.")

    print("\n=== Final Summary (untargeted) ===")
    for k, v in results.items():
        if v["success"]:
            print(f"{k:8s}: SUCCESS on idx={v['index']} -> pred={v['info']['pred']} (conf={v['info']['conf']:.4f}), params={v['info']['params']}  (see Images/{k}_idx{v['index']}.png)")
        else:
            print(f"{k:8s}: no success (checked {len(candidates)} images)")

if __name__ == "__main__":
    main()
