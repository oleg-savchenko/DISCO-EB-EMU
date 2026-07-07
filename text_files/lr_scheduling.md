# Learning Rate Scheduling: Current Implementation and Optimisation Options

## Current Implementation

Both `train.py` and `train_sobolev.py` use a **5-stage step-decay** schedule:

```
Stage 1: lr=1e-2, bs=1024, max_epochs=1000, patience=100
Stage 2: lr=1e-3, bs=1024, max_epochs=1000, patience=100
Stage 3: lr=1e-4, bs=1024, max_epochs=1000, patience=100
Stage 4: lr=1e-5, bs=1024, max_epochs=1000, patience=100
Stage 5: lr=1e-6, bs=1024, max_epochs=1000, patience=100
```

The LR is updated in-place at the start of each stage:
```python
opt_state_w.hyperparams["learning_rate"] = lr
opt_state_h.hyperparams["learning_rate"] = lr
```

Within each stage, the LR is **constant**. Early stopping fires after 100 consecutive
epochs without improvement in validation loss, then unconditionally advances to the
next stage. The stage progression always completes all 5 stages; there is no global
early exit.

The Adam second moments (`m`, `v`) and step counter are **carried over** between stages
— they are not reset. This means the adaptive scaling built up during stage 1 (large
gradients) continues to inform the update magnitudes in stage 5 (small gradients), which
is generally beneficial.

---

## What Is Good About This

1. **Log-spaced decay matches the loss landscape.** The loss falls steeply at first
   (large gradient norms, wide basin) and flattens later (small gradient norms, narrow
   minimum). Halving the LR by 10× at each stage matches this natural progression.

2. **Per-stage early stopping avoids over-computing.** Stopping after 100 non-improving
   epochs instead of running the full 1000 typically saves 50–80% of training time.

3. **Warm starts for Adam.** Reusing the accumulated second-moment estimates across
   stages keeps the effective per-parameter learning rate smooth — no "cold start"
   spike each time the LR changes.

4. **Joint optimizer (default) computes both gradients from one forward pass**, keeping
   weight and activation-hyperparameter updates numerically coherent (see
   `text_files/` for the gradient-coherence analysis).

---

## What Could Be Improved

### 1. Cosine annealing within each stage (moderate gain, easy to implement)

Currently the LR is constant within each stage. A cosine decay within the stage
produces smoother convergence and tends to settle into slightly deeper minima:

```
lr(t) = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(π · t / T))
```

With `lr_min = next_stage_lr` and `lr_max = current_stage_lr`, the end-of-stage LR
matches the start of the next stage, making the boundary seamless. In optax this is
`optax.cosine_decay_schedule(init_value=lr, decay_steps=T, alpha=lr_next/lr)`.

The practical effect is that the model arrives at the stage boundary already partially
adapted to the lower LR, reducing the "shock" when the stage flips. For the learnable
activations (`alpha`, `beta`), which have a more curved loss surface than the linear
weights, this smoother transition can matter.

### 2. ReduceLROnPlateau (more adaptive, minimal code change)

Replace the fixed stage durations with a single patience-based LR reduction loop:

```python
lr = lr_init
best_val = np.inf
no_improve = 0
while lr >= lr_min:
    # one epoch
    ...
    if val_loss < best_val:
        best_val = val_loss; no_improve = 0
    else:
        no_improve += 1
    if no_improve >= patience:
        lr *= reduction_factor   # e.g. 0.1
        opt_state_w.hyperparams["learning_rate"] = lr
        opt_state_h.hyperparams["learning_rate"] = lr
        no_improve = 0
```

This is strictly more adaptive than step-decay because the LR only drops when the model
has actually converged at the current scale. It avoids spending 100 epochs in a plateau
that would resolve with a smaller LR anyway. The downside is one more hyperparameter
(`reduction_factor`); 0.1 (one decade per plateau, same as the current schedule) is
a safe default.

### 3. Linear warmup at the start of stage 1

The network initialises with weights ~N(0, 1e-3) and activations near zero. Early
gradient estimates from random activations are noisy, and Adam can take oversized steps
if the initial second-moment estimate (which starts at zero, biased toward large values
after bias correction) is temporarily inaccurate.

Adding 50–100 epochs of linear warmup to stage 1 — LR climbing from 1e-4 to 1e-2 —
stabilises early training at essentially zero cost in epochs:

```python
# In optax:
schedule = optax.join_schedules(
    schedules=[
        optax.linear_schedule(1e-4, 1e-2, transition_steps=50 * n_batches),
        optax.constant_schedule(1e-2),
    ],
    boundaries=[50 * n_batches]
)
opt = optax.adam(learning_rate=schedule)
```

This is more useful for Sobolev training where the derivative loss has large gradients
early in training (the emulator Jacobians are initially very wrong).

### 4. Increasing batch size in later stages

Smith & Le (2017) showed that multiplying the batch size by k is approximately
equivalent to dividing the LR by k. For a fixed compute budget, using smaller batches
early (more gradient steps per epoch, better exploration) and larger batches late
(less noisy gradient estimates, better fine-tuning) can improve the final loss.

Concretely: `bs = [256, 512, 1024, 2048, 4096]` with constant LR would be roughly
equivalent to the current constant-bs step-decay schedule, but with more gradient
diversity early on. The main practical benefit is at small N (< 1000 samples), where
bs=1024 already covers the entire training set per epoch and increasing batch size has
no effect.

### 5. AdamW instead of Adam (regularisation for small N)

Adam has no weight decay. AdamW adds L2 regularisation in a way that is properly
decoupled from the adaptive learning rate (unlike L2 added to the loss, which Adam
rescales by its second-moment estimate). For the sweep over small N (100–1000 samples),
AdamW with `weight_decay=1e-4` can improve generalisation noticeably.

In optax: replace `optax.adam(lr)` with `optax.adamw(lr, weight_decay=1e-4)`.
The activation hyperparameters (alpha, beta) should typically be excluded from
weight decay via `optax.masked`.

---

## What Would Actually Help Most in Practice

The 5-stage step-decay schedule is already close to optimal for the current task.
The biggest remaining gains are not from LR scheduling but from:

1. **More training data** — error scales as N^{-1/3}; doubling data gives more
   improvement than any scheduling tweak.
2. **Sobolev training** (derivative supervision) — the LR schedule matters slightly
   more here because the combined loss has two competing terms that can pull in
   different directions during early stages.
3. **AdamW for small-N sweeps** — the only scheduling change likely to give a
   consistent improvement across the N=100–1000 regime.

Of the scheduling options above, **cosine annealing within stages** is the easiest
change with a clear theoretical basis and no new hyperparameters. **ReduceLROnPlateau**
is the most adaptive and avoids the arbitrary stage-length choice entirely.

---

## Reference: Optax Implementation of Cosine-within-Stage

```python
def make_cosine_stage_schedule(lr_stages, n_batches_per_stage):
    """
    Returns an optax schedule that does cosine decay within each stage
    and then drops to the next stage's LR.
    """
    schedules = []
    boundaries = []
    total = 0
    for i, lr in enumerate(lr_stages):
        lr_end = lr_stages[i + 1] if i + 1 < len(lr_stages) else lr * 0.1
        steps  = n_batches_per_stage[i]
        schedules.append(
            optax.cosine_decay_schedule(
                init_value=lr,
                decay_steps=steps,
                alpha=lr_end / lr,   # final fraction
            )
        )
        total += steps
        if i < len(lr_stages) - 1:
            boundaries.append(total)
    return optax.join_schedules(schedules, boundaries)
```

This requires moving from in-place `opt_state.hyperparams["learning_rate"] = lr`
to a proper optax schedule, which means the step counter must be tracked and passed
to the schedule function. The current in-place mutation approach is simpler but
incompatible with function-based schedules inside JIT.
