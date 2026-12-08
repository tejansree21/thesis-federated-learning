"""
RQ3 -- DP-SGD local training step via Opacus, wrapping the same real
FedProx local step (local_train.py) with per-sample gradient clipping and
calibrated Gaussian noise. Kept in its own module rather than a branch
inside local_train.py because Opacus wraps the model/optimizer/dataloader
objects themselves (GradSampleModule / DPOptimizer / a re-wrapped
DataLoader) -- a different enough contract to keep separate.

Real de-risking done before this was written (see CHECKLIST.md's Phase
4/5 entry): Opacus's ModuleValidator reports zero compatibility issues
against this model (the ViT backbone uses LayerNorm, not BatchNorm, so
none of Opacus's usual blockers apply), and an actual forward+backward+
optimizer DP-SGD step ran end-to-end on a real CPU smoke test.

Real fix found while wiring this into the actual FL round loop
(2026-09-21): an earlier version kept one persistent Opacus-wrapped model
per real client resident on the GPU for the whole run (needed, it seemed,
so the privacy accountant could see a continuous step history) -- with 8
real clients that's 8 full copies of the model plus Opacus's per-sample
gradient buffers all live at once, and it real-OOM'd on the first round.
The accountant only needs a persistent PrivacyEngine + a precomputed
noise_multiplier (both tiny); the model/optimizer/dataloader it trains
against can be rebuilt fresh each round exactly like every other real
mechanism in this project (one client's model on the GPU at a time). The
noise_multiplier is computed once up front via Opacus's own
get_noise_multiplier(), so every round's real epsilon composes correctly
through the same PrivacyEngine.accountant regardless of which model
object was attached to it that round.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from opacus import PrivacyEngine
from opacus.accountants.utils import get_noise_multiplier
from opacus.utils.batch_memory_manager import BatchMemoryManager

from model import DEVICE, load_state, new_model

BATCH_SIZE = 16
LR = 1e-5
MAX_GRAD_NORM = 1.0
TARGET_DELTA = 1e-5
# Real finding (2026-09-21): Opacus's vmap-based per-sample-gradient
# computation for this ViT backbone OOM'd on an 8GB GPU at the logical
# BATCH_SIZE=16 (even for a single client's forward+backward, no other
# model resident). BatchMemoryManager is Opacus's own real fix for exactly
# this case: it trains in smaller physical micro-batches under the hood
# while still accumulating gradients up to the logical batch size before
# clipping/noising/stepping, so the real privacy accounting (tied to
# BATCH_SIZE / n_examples) is unchanged. Real timing check on one real
# client (upenn_gbm_train, 2027 examples): physical batch 2 -> 343.9s,
# 4 -> 211.3s (fastest), 8 -> 404.4s (real non-monotonic slowdown, likely
# memory pressure near the 8GB ceiling) -- 4 is the real measured sweet
# spot, not a guess.
MAX_PHYSICAL_BATCH_SIZE = 4


def _strip_prefix(state):
    return {k.replace("_module.", "", 1): v for k, v in state.items()}


def get_accountant_state(client):
    """Real bug found 2026-10-08 (overnight review): a client's
    PrivacyEngine.accountant holds the real step history (noise_multiplier,
    sample_rate, n_steps per call) that `get_epsilon()` composes over --
    but nothing in run_rq3.py's checkpoint/resume path ever saved it, so a
    resumed run silently restarted accounting from zero, undercounting the
    real cumulative epsilon by exactly the rounds trained before the
    resume. Returns a JSON/torch-serializable dict (None for the no-DP
    control arm, which has no engine), to be saved into the round
    checkpoint and restored via `load_accountant_state` after a resume."""
    engine = client.get("engine")
    return engine.accountant.state_dict() if engine is not None else None


def load_accountant_state(client, state):
    """Counterpart to `get_accountant_state` -- restores a persisted
    accountant history onto a freshly-built PrivacyEngine (make_dp_client()
    always builds fresh, by design, to avoid keeping 8 real GPU-resident
    models alive at once; only the lightweight accountant needs to survive
    a resume, not the model/optimizer). No-op if there's no state or no
    engine (no-DP control arm)."""
    engine = client.get("engine")
    if engine is not None and state is not None:
        engine.accountant.load_state_dict(state)


def make_dp_client(train_ds, target_epsilon, rounds, local_epochs):
    """Real per-client accounting state, persisted across all rounds --
    NOT a GPU-resident model (see docstring above). target_epsilon=None is
    the no-DP control arm (epsilon = infinity)."""
    n_examples = len(train_ds)
    sample_rate = min(BATCH_SIZE / n_examples, 1.0) if n_examples > 0 else 1.0
    client = {"train_ds": train_ds, "n_examples": n_examples, "sample_rate": sample_rate,
              "engine": None, "noise_multiplier": None}
    if target_epsilon is None:
        return client

    epochs = max(rounds * local_epochs, 1)
    nm = get_noise_multiplier(target_epsilon=target_epsilon, target_delta=TARGET_DELTA,
                               sample_rate=sample_rate, epochs=epochs)
    client["engine"] = PrivacyEngine()
    client["noise_multiplier"] = nm
    return client


def local_train_dp(client, global_state, local_epochs=1, proximal_mu=0.0, lr=LR):
    """Builds a fresh model for this round, loads `global_state`, wraps it
    with the client's persistent PrivacyEngine (if any) using the
    precomputed noise_multiplier, trains `local_epochs` real epochs with
    FedProx's proximal penalty, and frees the GPU model before returning.
    Returns (updated_state, n_examples, metrics); metrics['epsilon_spent']
    is the client's real cumulative epsilon so far (None for no-DP)."""
    model = new_model()
    load_state(model, global_state)
    dl = DataLoader(client["train_ds"], batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
                     drop_last=client["n_examples"] > BATCH_SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    engine = client["engine"]
    prefix = ""
    if engine is not None:
        model, optimizer, dl = engine.make_private(
            module=model, optimizer=optimizer, data_loader=dl,
            noise_multiplier=client["noise_multiplier"], max_grad_norm=MAX_GRAD_NORM)
        prefix = "_module."

    loss_fn = nn.CrossEntropyLoss()
    model.train()
    total_loss, n_steps = 0.0, 0

    def _train_loop(loader):
        nonlocal total_loss, n_steps
        for imgs, labels in loader:
            if len(imgs) == 0:
                continue
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = loss_fn(logits, labels)
            if proximal_mu > 0:
                prox = sum((p - global_state[n.replace(prefix, "", 1)].to(DEVICE)).pow(2).sum()
                           for n, p in model.named_parameters())
                loss = loss + (proximal_mu / 2) * prox
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_steps += 1

    for _ in range(local_epochs):
        if engine is not None:
            with BatchMemoryManager(data_loader=dl, max_physical_batch_size=MAX_PHYSICAL_BATCH_SIZE,
                                     optimizer=optimizer) as mem_safe_dl:
                _train_loop(mem_safe_dl)
        else:
            _train_loop(dl)

    raw_state = model.state_dict()
    state = _strip_prefix(raw_state) if engine is not None else raw_state
    state = {k: v.detach().clone().cpu() for k, v in state.items()}
    eps = engine.get_epsilon(TARGET_DELTA) if engine is not None else None
    metrics = {"train_loss": total_loss / max(n_steps, 1), "epsilon_spent": eps}

    del model, optimizer, dl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return state, client["n_examples"], metrics
