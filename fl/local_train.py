"""
Local training step, run directly in-process for each real client in turn
(no Flower/Ray -- see CHECKLIST.md's Phase 2 entry for why: Ray can't
initialize on this native-Windows setup, `AssignProcessToJobObject()
failed`, and the actual research requirement is genuine multi-round
train->aggregate->broadcast FL mechanics, not the Flower package
specifically). Sequential-in-process is also simply correct here: the GPU
is single-tenant, so nothing would run concurrently under Flower's
simulation either.

Serves FedAvg, FedProx, and FedPer's local step (SCAFFOLD's local step
needs the extra control-variate correction and lives in scaffold.py to
keep this function's contract simple).
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import DEVICE, clone_state, load_state

BATCH_SIZE = 16
LR = 1e-5


def local_train(model, train_ds, local_epochs=1, lr=LR, proximal_mu=0.0):
    """Trains `model` in place starting from its current weights. Set
    proximal_mu > 0 for FedProx; 0.0 (default) is plain FedAvg's local step.
    Returns (updated_state, n_examples, metrics)."""
    global_state = clone_state(model) if proximal_mu > 0 else None
    dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2,
                     drop_last=len(train_ds) > BATCH_SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    total_loss, n_steps = 0.0, 0
    for _ in range(local_epochs):
        for imgs, labels in dl:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = loss_fn(logits, labels)
            if proximal_mu > 0:
                prox = sum((p - global_state[k].to(DEVICE)).pow(2).sum()
                           for k, p in model.named_parameters())
                loss = loss + (proximal_mu / 2) * prox
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_steps += 1

    return clone_state(model), len(train_ds), {"train_loss": total_loss / max(n_steps, 1)}


@torch.no_grad()
def evaluate(model, dataset, batch_size=BATCH_SIZE):
    if dataset is None or len(dataset) == 0:
        return {"loss": 0.0, "accuracy": 0.0, "n": 0}
    dl = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    loss_fn = nn.CrossEntropyLoss()
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for imgs, labels in dl:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        logits = model(imgs)
        loss = loss_fn(logits, labels)
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        n += len(labels)
    return {"loss": total_loss / max(n, 1), "accuracy": correct / max(n, 1), "n": n}
