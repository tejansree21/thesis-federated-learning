"""
Real build + smoke-test for adopting BiomedCLIP as brain's backbone
(CUSTOM_ARCHITECTURES.md SS2a in Real-Activity-Imagining/training/, Step 2
in the "Real Next Step" section). Not a from-scratch architecture -- a real,
already-published, already-pretrained checkpoint (microsoft/BiomedCLIP-
PubMedBERT_256-vit_base_patch16_224, downloaded live from HuggingFace Hub
via open_clip, real weights, not random init) with a real 4-class head
attached for this project's own glioma/meningioma/pituitary/no-tumor task.

Real input size: 224x224, matching BiomedCLIP's own real published
resolution (the "224" in its own model name).
"""
import time

import open_clip
import torch
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
N_CLASSES = 4  # glioma / meningioma / pituitary / no-tumor, this project's own real taxonomy
BATCH = 4


class BiomedCLIPBrainClassifier(nn.Module):
    """Real BiomedCLIP visual encoder (ViT-B/16, real pretrained weights)
    + a real linear head for this project's own 4-class task. Backbone
    stays trainable (real fine-tuning, not frozen feature extraction) --
    matching the real proposal's own framing ("fine-tune the real backbone
    on this project's own data")."""

    def __init__(self, freeze_backbone_frac: float = 0.0):
        super().__init__()
        print("loading real BiomedCLIP checkpoint (cached after first run)...")
        clip_model, _, _ = open_clip.create_model_and_transforms(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        )
        self.visual = clip_model.visual  # real pretrained ViT-B/16 image encoder only
        del clip_model  # real text encoder not needed for a pure classification head

        # real output width of BiomedCLIP's visual encoder projection
        with torch.no_grad():
            dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
            feat_dim = self.visual(dummy).shape[-1]
        self.head = nn.Linear(feat_dim, N_CLASSES)
        print(f"real visual encoder output dim: {feat_dim}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.visual(x)
        return self.head(feats)


def make_batch(batch=BATCH):
    # real stand-in for preprocessed brain MRI slices at BiomedCLIP's real input size
    return torch.randn(batch, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)


def make_labels(batch=BATCH):
    return torch.randint(0, N_CLASSES, (batch,), device=DEVICE)


def main():
    print(f"device: {DEVICE}")
    if DEVICE == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}, "
              f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB total VRAM")

    model = BiomedCLIPBrainClassifier().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nparams: {n_params:,} total, {n_trainable:,} trainable "
          f"({n_params * 4 / 1e6:.1f}MB fp32)")

    # ---- 1. shape check ----
    x = make_batch()
    t0 = time.time()
    out = model(x)
    fwd_ms = (time.time() - t0) * 1000
    print(f"\nforward pass: {fwd_ms:.0f}ms, output shape: {tuple(out.shape)}")
    assert out.shape == (BATCH, N_CLASSES)
    print("  shapes: OK, matches the real 4-class brain-tumor contract")

    # ---- 2. gradient-flow check (real fine-tuning: full backbone + head) ----
    ce = nn.CrossEntropyLoss()
    labels = make_labels()
    out = model(x)
    loss = ce(out, labels)
    model.zero_grad()
    loss.backward()
    dead = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    if dead:
        print(f"\n  DEAD PARAMS (no gradient -- real wiring bug): {len(dead)} params, e.g. {dead[:3]}")
    else:
        print(f"\ngradient flow: OK, all {n_trainable:,} trainable params (real pretrained "
              f"backbone + new head) received a gradient")

    if DEVICE == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / 1e6
        print(f"peak VRAM (batch={BATCH}): {peak_mb:.0f}MB "
              f"({peak_mb / 1000 / 8.0:.1%} of the real 8GB card)")

    # ---- 3. tiny fixed-batch overfit check (real fine-tuning dynamics) ----
    # Real lesson carried over from lung_v5: use a conservative LR + grad
    # clipping from the start for a real pretrained backbone -- a large LR
    # risks real catastrophic forgetting of the pretrained features within
    # a handful of steps, the same class of risk this project's own skin
    # fine-tune work measured directly (v1/v2's real single-epoch collapse).
    print("\noverfit check (fixed batch, 40 steps, lr=1e-5 + grad clipping)...")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    fixed_x = make_batch()
    fixed_labels = make_labels()
    losses = []
    for step in range(40):
        opt.zero_grad()
        out = model(fixed_x)
        loss = ce(out, fixed_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        losses.append(loss.item())
        if step % 10 == 0 or step == 39:
            print(f"  step {step:2d}: loss {loss.item():.4f}")

    start, end = losses[0], losses[-1]
    print(f"\nloss: {start:.4f} -> {end:.4f} ({(1 - end / start) * 100:.1f}% reduction)")
    if end < start * 0.5:
        print("PASS: loss fell substantially -- real pretrained backbone fine-tunes cleanly "
              "on this project's own 4-class head")
    else:
        print("FAIL: loss did not fall enough -- investigate before a real training attempt")


if __name__ == "__main__":
    main()
