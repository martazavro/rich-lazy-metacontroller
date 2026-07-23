"""
A-B-A continual-learning testbed 
inputs: 12 one-hot (0-5 = task A, 6-11 = task B)
outputs: 4 = [sum_x, sum_y, win_x, win_y] on ring
target rule: winter = summer + rule; rule_B = rule_A + offset
metrics: transfer, interference, generalization,     summer-memory, subspace principal angle, trial-wise (batch=1) MASKED SGD: summer sub-trial  updates summer dims, winter sub-trial winter dims;
at retest winter feedback is withheld

trial_step below is the per-example analogue of your eq_dW1/eq_dW2: a single trial is
just Sx = x x^T, Syx = (mask*target) x^T (rank-1)
"""
import numpy as np


def make_task(rule_A_deg, offset_deg, seed=0, n_stim=6):
    """Return targets (4 x 12) and angle for a two-task A-B-A schedule.
    Inputs are one-hot: dims 0..5 = task A stimuli, 6..11 = task B stimuli.
    Output dims: [summer_x, summer_y, winter_x, winter_y] on the unit circle."""
    r = np.random.default_rng(seed)
    rule_A = np.deg2rad(rule_A_deg)
    rule_B = np.deg2rad(rule_A_deg + offset_deg)
    def summer_angles():
        base = np.deg2rad(np.arange(n_stim) * 60.0)             # 60 deg spacing
        return base + np.deg2rad(r.normal(0, 15, n_stim)) # + noise (sd 15 deg)
    sumA, sumB = summer_angles(), summer_angles()
    winA, winB = sumA + rule_A, sumB + rule_B
    T = np.zeros((4, 2 * n_stim))
    for k, (s, w) in enumerate([(sumA, winA), (sumB, winB)]):
        idx = np.arange(n_stim) + k * n_stim
        T[0, idx] = np.cos(s); T[1, idx] = np.sin(s)
        T[2, idx] = np.cos(w); T[3, idx] = np.sin(w)
    return dict(T=T, sumA=sumA, sumB=sumB, winA=winA, winB=winB,
                rule_A=rule_A, rule_B=rule_B, n_stim=n_stim)


def trial_step(W1, W2, i, target, mask, lr, n_in):
    x = np.zeros(n_in); x[i] = 1.0
    h = W1 @ x                # hidden activation (= column i of W1)
    yhat = W2 @ h                    # 4-d prediction
    e = mask * (target - yhat)    
    gW2 = np.outer(e, h)
    gW1 = np.outer(W2.T @ e, x)
    return W1 + lr * gW1, W2 + lr * gW2

SUM_MASK = np.array([1., 1., 0., 0.])
WIN_MASK = np.array([0., 0., 1., 1.])

def run_phase(W1, W2, task, item_ids, lr, n_blocks, held_out=None,
              update_winter=True, log_block_winter=False, rng=None,
              record=None, phase_tag=None, trial_acc=None):
    T, n_in = task['T'], task['T'].shape[1]
    winter_log = []
    for b in range(n_blocks):
        order = list(item_ids)
        if rng is not None: rng.shuffle(order)
        block_win_acc = []
        for i in order:
            # summer accuracy logged BEFORE its update, as train_participant_schedule does
            if trial_acc is not None:
                trial_acc.append(summer_acc_item(W1, W2, task, i))
            # summer sub-trial (always feedback)
            W1, W2 = trial_step(W1, W2, i, T[:, i], SUM_MASK, lr, n_in)
            # measure winter response BEFORE winter feedback (transfer/retest read)
            if log_block_winter:
                block_win_acc.append(winter_acc_item(W1, W2, task, i))
            # winter sub-trial (feedback unless withheld)
            give = update_winter and (held_out is None or i != held_out)
            if give:
                W1, W2 = trial_step(W1, W2, i, T[:, i], WIN_MASK, lr, n_in)
        if log_block_winter:
            winter_log.append(np.mean(block_win_acc))
        if record is not None:
            w, s, loss = eval_block(W1, W2, task, item_ids, held_out)
            record.append((phase_tag, w, s, loss))
    return W1, W2, winter_log


def predict(W1, W2, i, n_in):
    x = np.zeros(n_in); x[i] = 1.0
    return W2 @ (W1 @ x)

def ang(v2):  # angle of a 2-vector
    return np.arctan2(v2[1], v2[0])

def acc_from_err(err_rad):
    err = np.abs((err_rad + np.pi) % (2 * np.pi) - np.pi)
    return 1.0 - err / np.pi

def winter_acc_item(W1, W2, task, i):
    y = predict(W1, W2, i, task['T'].shape[1])
    true_w = ang(task['T'][2:4, i])
    return acc_from_err(ang(y[2:4]) - true_w)

def summer_acc_item(W1, W2, task, i):
    y = predict(W1, W2, i, task['T'].shape[1])
    true_s = ang(task['T'][0:2, i])
    return acc_from_err(ang(y[0:2]) - true_s)

def rule_response(W1, W2, task, i):
    """Offset between produced winter angle and TRUE summer angle (= inferred rule)."""
    y = predict(W1, W2, i, task['T'].shape[1])
    return ang(y[2:4]) - ang(task['T'][0:2, i])

def interference(W1, W2, task, A_ids):
    """p(rule B): fraction of A stimuli whose inferred rule is closer to rule_B than rule_A."""
    d = lambda a, b: np.abs((a - b + np.pi) % (2*np.pi) - np.pi)
    votes = []
    for i in A_ids:
        rr = rule_response(W1, W2, task, i)
        votes.append(1.0 if d(rr, task['rule_B']) < d(rr, task['rule_A']) else 0.0)
    return np.mean(votes)

def principal_angle(W1, A_ids, B_ids, k=2):
    """smallest principal angle in deg between the k-dim PC subspaces of the
    hidden reps for A vs B stimuli"""
    def comps(H):                                   # H: (n_stim, hidden), like sklearn PCA input
        Hc = np.nan_to_num(H - H.mean(axis=0, keepdims=True))
        _, _, Vt = np.linalg.svd(Hc, full_matrices=False)
        return Vt[:k]                               # (k, hidden) == pca.components_
    CA, CB = comps(W1[:, A_ids].T), comps(W1[:, B_ids].T)
    s = np.linalg.svd(CA @ CB.T, compute_uv=False)
    return np.rad2deg(np.arccos(np.clip(s.max(), -1, 1)))

def hidden_dim(W1, ids, thresh=0.99):
    H = W1[:, ids]; Hc = H - H.mean(axis=1, keepdims=True)
    s = np.linalg.svd(Hc, compute_uv=False) ** 2
    if s.sum() == 0: return 0
    return int(np.searchsorted(np.cumsum(s) / s.sum(), thresh) + 1)

def eval_block(W1, W2, task, ids, held):
    """Post-block winter acc, summer acc, and MSE loss over the trained items."""
    n_in = task['T'].shape[1]
    win = [winter_acc_item(W1, W2, task, i) for i in ids if i != held]
    summ = [summer_acc_item(W1, W2, task, i) for i in ids]
    loss = 0.0
    for i in ids:
        d = task['T'][:, i] - predict(W1, W2, i, n_in)
        if i == held: d = d * SUM_MASK          # winter of held-out stim is never a target
        loss += 0.5 * np.sum(d ** 2)
    return np.mean(win), np.mean(summ), loss


def run_aba(gamma, offset_deg, seed=0, hidden=50, lr=0.01, n_blocks=1000,
            rule_A_deg=120.0, record=False, readout_std=1e-3, early_blocks=10):
    n_stim = 6; n_in = 2 * n_stim
    task = make_task(rule_A_deg, offset_deg, seed=seed, n_stim=n_stim)
    A_ids = list(range(n_stim)); B_ids = list(range(n_stim, 2*n_stim))
    held = A_ids[-1]                          # one held-out A stimulus (winter never trained)
    r = np.random.default_rng(seed)
    # ex_initializer_ (neural_network.py): embedding std = gamma, readout std ALWAYS 1e-3
    W1 = gamma * r.normal(size=(hidden, n_in))
    W2 = readout_std * r.normal(size=(4, hidden))
    rng = np.random.default_rng(seed + 100)
    rec = [] if record else None


    tacc = []
    W1, W2, _ = run_phase(W1, W2, task, A_ids, lr, early_blocks, held_out=held, rng=rng,
                          record=rec, phase_tag="A", trial_acc=tacc)
    summer_early = float(np.mean(tacc))
    W1, W2, _ = run_phase(W1, W2, task, A_ids, lr, n_blocks - early_blocks, held_out=held,
                          rng=rng, record=rec, phase_tag="A")
    # ann.py:compute_transfer_anns uses A1_accuracy[-6:] -- all 6 A stimuli, test stim included
    lastA_win = np.mean([winter_acc_item(W1, W2, task, i) for i in A_ids])
    summerA   = np.mean([summer_acc_item(W1, W2, task, i) for i in A_ids])
    gen       = winter_acc_item(W1, W2, task, held)
    pa_afterA = principal_angle(W1, A_ids, B_ids)
    dimA      = hidden_dim(W1, A_ids + B_ids)

    # train B; log winter acc of B stimuli per block -> first-block = transfer read
    W1, W2, winlog_B = run_phase(W1, W2, task, B_ids, lr, n_blocks,
                                 log_block_winter=True, rng=rng,
                                 record=rec, phase_tag="B")
    firstB_win = winlog_B[0]
    transfer   = firstB_win - lastA_win      
    pa_afterB  = principal_angle(W1, A_ids, B_ids)
    dimB       = hidden_dim(W1, A_ids + B_ids)

    # retest A, winter withheld -> read interference
    W1, W2, _ = run_phase(W1, W2, task, A_ids, lr, n_blocks,
                          update_winter=False, rng=rng,
                          record=rec, phase_tag="retest")
    interf = interference(W1, W2, task, A_ids)

    return dict(transfer=transfer, interference=interf, generalization=gen,
                summer=summer_early, summer_final=summerA,
                pa_A=pa_afterA, pa_B=pa_afterB,
                dimA=dimA, dimB=dimB, lastA_win=lastA_win, firstB_win=firstB_win,
                record=rec, W1=W1, W2=W2, task=task,
                A_ids=A_ids, B_ids=B_ids, held=held)


import matplotlib.pyplot as plt


RICH, LAZY = 1e-3, 2.0
COND = [(0, "Same"), (30, "Near"), (180, "Far")]

def plot_learning_curves(rich=RICH, lazy=LAZY, lr=0.01, n_blocks=300, seed=0):

    fig, ax = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for c, (off, name) in enumerate(COND):
        for scale, lab, color in [(rich, "rich", "C0"), (lazy, "lazy", "C1")]:
            rec = run_aba(scale, off, seed=seed, lr=lr, n_blocks=n_blocks,
                          record=True)["record"]
            w = np.array([r[1] for r in rec]); s = np.array([r[2] for r in rec])
            loss = np.array([r[3] for r in rec]); x = np.arange(len(rec))
            ax[0, c].semilogy(x, loss + 1e-6, color=color, label=lab)
            ax[1, c].plot(x, w, color=color, label=f"{lab} winter")
            ax[1, c].plot(x, s, color=color, ls=":", alpha=0.6)
        for a in (ax[0, c], ax[1, c]):
            a.axvline(n_blocks - 0.5, color="k", lw=0.6, ls="--", alpha=0.5)
            a.axvline(2 * n_blocks - 0.5, color="k", lw=0.6, ls="--", alpha=0.5)
        ax[0, c].set_title(f"{name}  (rule offset {off}°)")
        ax[1, c].set_xlabel("block  (A | B | retest-A)")
    ax[0, 0].set_ylabel("training loss (log)"); ax[1, 0].set_ylabel("accuracy")
    ax[0, 0].legend(frameon=False); ax[1, 0].legend(frameon=False, fontsize=8)
    ax[1, 0].text(0.02, 0.05, "solid = winter (rule) · dotted = summer (memory)",
                  transform=ax[1, 0].transAxes, fontsize=7, alpha=0.7)
    fig.suptitle("Learning curves across A → B → retest-A ", y=1.0)
    fig.tight_layout(); return fig

def plot_transfer_interference(rich=RICH, lazy=LAZY, lr=0.01, n_blocks=1000, seeds=4):

    def agg(scale, off):
        rs = [run_aba(scale, off, seed=s, lr=lr, n_blocks=n_blocks) for s in range(seeds)]
        m = lambda k: np.mean([r[k] for r in rs]); e = lambda k: np.std([r[k] for r in rs])/np.sqrt(seeds)
        return {k: (m(k), e(k)) for k in ("transfer", "interference")}
    names = [n for _, n in COND]; xpos = np.arange(len(COND)); wdt = 0.35
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for j, metric in enumerate(["transfer", "interference"]):
        for k, (scale, lab, color) in enumerate([(rich, "rich", "C0"), (lazy, "lazy", "C1")]):
            vals = [agg(scale, off)[metric] for off, _ in COND]
            ax[j].bar(xpos + (k - 0.5) * wdt, [v[0] for v in vals], wdt,
                      yerr=[v[1] for v in vals], label=lab, color=color, capsize=3)
        ax[j].set_xticks(xpos); ax[j].set_xticklabels(names)
        ax[j].set_title(metric); ax[j].axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel("Δ winter accuracy  (higher = better transfer)")
    ax[1].set_ylabel("p(rule B) at retest  (higher = more interference)")
    ax[0].legend(frameon=False); fig.tight_layout(); return fig

def plot_rich_lazy_profile(rich=RICH, lazy=LAZY, off=30, lr=0.01, n_blocks=1000, seeds=4):

    keys = ["interference", "transfer", "generalization", "summer", "pa_B"]
    titles = ["interference", "transfer", "generalization\n(held-out winter)",
              "summer accuracy\n(memorization)", "principal angle\n(A vs B subspace)"]
    def agg(scale):
        rs = [run_aba(scale, off, seed=s, lr=lr, n_blocks=n_blocks) for s in range(seeds)]
        return {k: (np.mean([r[k] for r in rs]), np.std([r[k] for r in rs])/np.sqrt(seeds)) for k in keys}
    R, L = agg(rich), agg(lazy)
    fig, ax = plt.subplots(1, 5, figsize=(15, 3.2))
    for j, k in enumerate(keys):
        ax[j].bar([0, 1], [R[k][0], L[k][0]], yerr=[R[k][1], L[k][1]],
                  color=["C0", "C1"], capsize=3)
        ax[j].set_xticks([0, 1]); ax[j].set_xticklabels(["rich", "lazy"])
        ax[j].set_title(titles[j], fontsize=9)
    fig.suptitle(f"Rich vs lazy in the Near condition (rich = lumper, lazy = splitter)", y=1.05)
    fig.tight_layout(); return fig

def plot_hidden_pca(rich=RICH, lazy=LAZY, off=30, lr=0.01, n_blocks=1000, seed=0):

    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
    for c, (scale, lab) in enumerate([(rich, "rich"), (lazy, "lazy")]):
        out = run_aba(scale, off, seed=seed, lr=lr, n_blocks=n_blocks)
        W1, A_ids, B_ids = out["W1"], out["A_ids"], out["B_ids"]
        H = W1[:, A_ids + B_ids]; Hc = H - H.mean(axis=1, keepdims=True)
        U, s, Vt = np.linalg.svd(Hc, full_matrices=False)
        P = (U[:, :2].T @ Hc).T                       # (12, 2) projection
        nA = len(A_ids)
        ax[c].scatter(P[:nA, 0], P[:nA, 1], c="C0", label="task A", s=60)
        ax[c].scatter(P[nA:, 0], P[nA:, 1], c="C3", label="task B", s=60, marker="^")
        ax[c].set_title(f"{lab}  (PA = {out['pa_B']:.0f}°)")
        ax[c].set_xlabel("PC1"); ax[c].set_ylabel("PC2"); ax[c].legend(frameon=False)

    fig.tight_layout(); return fig

if __name__ == "__main__":
    plot_learning_curves().savefig("fig_curves.png", dpi=90, bbox_inches="tight")
    plot_transfer_interference().savefig("fig_transfer_interf.png", dpi=90, bbox_inches="tight")
    plot_rich_lazy_profile().savefig("fig_profile.png", dpi=90, bbox_inches="tight")
    plot_hidden_pca().savefig("fig_pca.png", dpi=90, bbox_inches="tight")
    print("saved figures")
