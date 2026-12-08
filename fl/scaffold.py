"""
SCAFFOLD (Karimireddy et al. 2020) -- the control-variate mechanism from
the locked FL-mechanism decision. Each client keeps a persistent local
control variate c_i across rounds (held in `run_experiment.py`'s
`client_controls` dict, since this is a single sequential process, not
separate Flower actors -- persistence is just "don't overwrite the dict
entry between rounds", no special state-management API needed).

Local step (option II from the paper): during each local SGD step, the
client's gradient is corrected by (c_i - c_global) before the optimizer
applies it, pulling local updates back toward the direction the *global*
model would have taken -- the actual fix for client drift, not just a
same-shaped alternative to FedAvg.

Real bug #1, found and fixed 2026-09-20: the first version of this used
AdamW as the local optimizer, matching FedAvg/FedProx. SCAFFOLD's option-II
control-variate update, `c_i^+ = c_i - c + (x - y_i) / (K * eta_l)`, is
derived assuming plain SGD, where per-step displacement is proportional to
the true gradient. AdamW's per-parameter adaptive normalization makes
per-step displacement roughly O(eta_l) *regardless* of the true gradient's
scale, so the recovered "control variate" wasn't a meaningful gradient
estimate at all -- it was near-arbitrary noise on the scale of the raw
gradients it then got added to every subsequent step. Switched to plain SGD.

Real bug #2, same day: SGD *with momentum=0.9* still diverged, just slower
-- stuck at random-chance through round 2, NaN on 3 of 8 clients by round
3. Same root cause, one layer deeper: `eff_lr = lr * n_steps` in the
option-II formula assumes *vanilla* SGD, where total displacement over K
steps is proportional to K. Momentum breaks that proportionality --
velocity carries over between steps, so for any client with a real,
consistent gradient direction, total displacement over K steps is
amplified by roughly 1/(1-momentum) ~= 10x at momentum=0.9, not K. That
made `eff_lr` (and therefore `new_c_local`) ~10x too small in the
denominator, i.e. `c_local` came out ~10x too large. It then gets added
directly to next round's raw gradients, swamping them.

This exactly explains the asymmetry that was actually observed: the 5
single-class clients (already near-zero real loss/gradient from round 1)
showed almost no effect, since there was barely any real momentum signal
to amplify either way. The 3 multi-class clients (real, ongoing gradient
signal each round) blew up, because momentum meaningfully amplified their
displacement -- loss grew 3-5x from round 1 to round 2 on exactly those
3, nowhere else. Fix: momentum=0. Keeps the option-II derivation's
plain-SGD assumption actually true, rather than trying to derive a
momentum-compensated version of the formula.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import DEVICE, clone_state

BATCH_SIZE = 16
LR = 1e-3  # plain SGD needs a real, higher lr than AdamW's 1e-5 to make comparable
           # progress fine-tuning a large pretrained backbone -- not a typo vs local_train.py's LR.
MOMENTUM = 0.0  # must stay 0 -- see bug #2 above; momentum breaks the option-II derivation's
                # K-proportional-displacement assumption, not just a speed/quality tradeoff.


def local_train_scaffold(model, train_ds, c_global, c_local, local_epochs=1, lr=LR):
    """c_global, c_local: state dicts (same keys as model.state_dict()), CPU
    tensors. Returns (updated_model_state, new_c_local, n_examples, n_steps,
    metrics) -- n_steps is needed by the caller for the option-II c_local
    update."""
    x_state = clone_state(model)  # the round-starting global weights (y_i <- x)
    dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2,
                     drop_last=len(train_ds) > BATCH_SIZE)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM)
    loss_fn = nn.CrossEntropyLoss()
    keys = list(x_state.keys())
    c_glob_dev = {k: c_global[k].to(DEVICE) for k in keys}
    c_loc_dev = {k: c_local[k].to(DEVICE) for k in keys}

    model.train()
    total_loss, n_steps = 0.0, 0
    for _ in range(local_epochs):
        for imgs, labels in dl:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = loss_fn(logits, labels)
            loss.backward()
            with torch.no_grad():
                for k, p in model.named_parameters():
                    if p.grad is not None:
                        p.grad += c_loc_dev[k] - c_glob_dev[k]
            optimizer.step()
            total_loss += loss.item()
            n_steps += 1

    y_state = clone_state(model)
    eff_lr = lr * max(n_steps, 1)  # total local displacement's effective step size
    new_c_local = {}
    for k in keys:
        # c_i^+ = c_i - c + (x - y_i) / (K * lr)
        new_c_local[k] = c_local[k] - c_global[k] + (x_state[k] - y_state[k]) / eff_lr

    return y_state, new_c_local, len(train_ds), n_steps, {"train_loss": total_loss / max(n_steps, 1)}
