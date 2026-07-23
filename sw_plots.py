import numpy as np
import matplotlib.pyplot as plt


def plot_task_structure(T, n_stim, rule):
    """T: (4, 2*n_stim) target. Shows task-A block, its spectrum, and the ring geometry."""
    A = T[:, :n_stim]
    s = np.linalg.svd(A, compute_uv=False)
    R = np.array([[np.cos(rule), -np.sin(rule)], [np.sin(rule), np.cos(rule)]])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    im = ax[0].imshow(A, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax[0].set_yticks(range(4)); ax[0].set_yticklabels(["sum x", "sum y", "win x", "win y"])
    ax[0].set_xlabel("task A stimulus"); ax[0].set_title(r"$\Sigma_{yx}$ (task A)")
    plt.colorbar(im, ax=ax[0])
    # ax[1].bar(range(len(s)), s, color=["C0", "C0", "0.8", "0.8"])
    # ax[1].set_title(f"singular values (rank {np.linalg.matrix_rank(A)})\n$s_1/s_2$ = {s[0]/s[1]:.2f}")
    # ax[1].set_xlabel("mode"); ax[1].set_ylabel(r"$s_\alpha$")
    ax[1].scatter(A[0], A[1], c="C0", s=70, label="summer")
    ax[1].scatter(A[2], A[3], c="C3", s=70, marker="^", label="winter")
    for k in range(A.shape[1]):
        ax[1].plot([A[0, k], A[2, k]], [A[1, k], A[3, k]], "k-", lw=0.4, alpha=0.4)
    ax[1].set_aspect("equal"); ax[2].legend(frameon=False, fontsize=8)
    ax[1].set_title(f"winter = summer rotated\n(exact: {np.allclose(A[2:4], R @ A[0:2])})")
    fig.tight_layout(); return fig


def plot_step_signature(loss, modes, tgt, labels=("rich", "lazy"), colors=("C0", "C1")):
    """loss/modes: dict label -> array. loss[l] is (T,), modes[l] is (T, k)."""
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for lab, col in zip(labels, colors):
        L = np.asarray(loss[lab]); S = np.asarray(modes[lab])
        ax[0].semilogy(L + 1e-12, col, label=lab)
        # ax[1].plot((L[0] - L) / (L[0] - L[-1]), col, label=lab)
        # for m in range(S.shape[1]):
        #     ax[2].plot(S[:, m], col, ls=["-", "--"][m % 2], lw=1.4, label=f"{lab} mode {m+1}")
    # for v in np.atleast_1d(tgt):
    #     ax[2].axhline(v, color="k", lw=0.5, ls=":", alpha=0.5)
    ax[0].set_title("training loss (log)")
    # ax[1].set_title("fraction of loss drop completed\n(rich = plateau then step)")
    # ax[1].set_ylim(-0.05, 1.05)
    # ax[2].set_title(r"effective singular values $a_\alpha(t)$")
    for a in ax:
        a.set_xlabel("iterations"); a.legend(frameon=False, fontsize=7)
    fig.tight_layout(); return fig


def plot_step_separation(runs, pred, obs):
    """runs: list of (title, S, tgt, t50). pred/obs: singular-value ratio vs observed ratio."""
    fig, ax = plt.subplots(1, len(runs) + 1, figsize=(4 * (len(runs) + 1), 3.4))
    for j, (title, S, tgt, t50) in enumerate(runs):
        for m in range(S.shape[1]):
            ax[j].plot(S[:, m], lw=1.5, label=f"mode {m+1}")
            ax[j].axvline(t50[m], color=f"C{m}", ls=":", lw=0.8)
        ax[j].set_title(title); ax[j].set_xlabel("iterations")
        ax[j].legend(frameon=False, fontsize=8)
    ax[0].set_ylabel(r"$a_\alpha(t)$")
    ax[-1].plot(pred, obs, "o-", color="C3")
    lim = [1, max(max(pred), max(obs)) * 1.1]
    ax[-1].plot(lim, lim, "k--", lw=0.8, label="y = x")
    ax[-1].set_xlabel("predicted  $s_1/s_2$"); ax[-1].set_ylabel("observed  $t_{50}$ ratio")
    ax[-1].set_title("step separation follows theory"); ax[-1].legend(frameon=False)
    fig.tight_layout(); return fig


def plot_multistep(loss, S, tgt, title=""):
    """The staircase: loss, fraction complete, and staged modes coloured by group."""
    L = np.asarray(loss); S = np.asarray(S)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].semilogy(L + 1e-12, "C0"); ax[0].set_title("training loss (log)")
    ax[1].plot((L[0] - L) / (L[0] - L[-1]), "C0")
    ax[1].set_title("fraction of loss drop\n(one plateau per mode group)")
    for k in range(S.shape[1]):
        if tgt[k] < 1e-6:
            continue
        grp = "shared" if k < 2 else "difference"
        ax[2].plot(S[:, k], lw=1.5, color="C0" if k < 2 else "C3",
                   ls="-" if k % 2 == 0 else "--",
                   label=f"mode {k+1} (s={tgt[k]:.2f}, {grp})")
        ax[2].axhline(tgt[k], color="k", lw=0.4, ls=":", alpha=0.4)
    ax[2].set_title(r"$a_\alpha(t)$: staged modes"); ax[2].legend(frameon=False, fontsize=7)
    for a in ax:
        a.set_xlabel("iterations")
    fig.suptitle(title, y=1.03); fig.tight_layout(); return fig


def plot_two_scores(traces, titles, ylabels, ylim=(-0.03, 1.05)):
    """traces: list of dicts label -> (array or (solid, dotted)). One panel per dict."""
    n = len(traces)
    fig, ax = plt.subplots(1, n, figsize=(5.5 * n, 3.6), squeeze=False)
    for j, tr in enumerate(traces):
        for (lab, col), v in tr.items():
            if isinstance(v, tuple):
                ax[0, j].plot(v[0], col, label=lab)
                ax[0, j].plot(v[1], col, ls=":", alpha=0.6)
            else:
                ax[0, j].plot(v, col, label=lab)
        ax[0, j].set_title(titles[j]); ax[0, j].set_xlabel("iterations")
        ax[0, j].set_ylabel(ylabels[j]); ax[0, j].set_ylim(*ylim)
        ax[0, j].legend(frameon=False, fontsize=8)
    fig.tight_layout(); return fig


def plot_controller_run(log, title="", beta=6.0):
    """Scores + choice, policy vs score gap, Q-values, cumulative reward."""
    sL = np.array(log["sL"]); sR = np.array(log["sR"])
    QL = np.array(log["QL"]); QR = np.array(log["QR"])
    a = np.array([1 if x == "R" else 0 for x in log["a"]]); t = np.arange(len(a))
    z = beta * np.stack([QL, QR]); z = z - z.max(0)
    pr = np.exp(z)[1] / np.exp(z).sum(0)
    r_ctrl = np.where(a == 1, sR, sL); r_or = np.maximum(sL, sR)
    fig, ax = plt.subplots(1, 4, figsize=(19, 3.6))
    lo, hi = min(sL.min(), sR.min()), max(sL.max(), sR.max())
    ax[0].plot(t, sL, "C1", label="lazy"); ax[0].plot(t, sR, "C0", label="rich")
    ax[0].fill_between(t, lo, hi, where=a == 1, color="C0", alpha=.08, step="mid")
    ax[0].fill_between(t, lo, hi, where=a == 0, color="C1", alpha=.08, step="mid")
    ax[0].set_title(f"{title}: scores + choice (blue=rich)"); ax[0].legend(frameon=False)
    ax[1].plot(t, pr, "k"); ax[1].set_ylim(-.02, 1.02); ax[1].set_title("P(pick rich)")
    axb = ax[1].twinx(); axb.plot(t, sR - sL, "C2", alpha=.5)
    axb.axhline(0, color="C2", ls=":", lw=.5); axb.set_ylabel("score gap  sR - sL", color="C2")
    ax[2].plot(t, QL, "C1", label="Q(lazy)"); ax[2].plot(t, QR, "C0", label="Q(rich)")
    ax[2].set_title("controller Q-values"); ax[2].legend(frameon=False)
    ax[3].plot(t, np.cumsum(r_or), "k--", label="oracle")
    ax[3].plot(t, np.cumsum(r_ctrl), "C3", label="controller")
    ax[3].plot(t, np.cumsum(sL), "C1", alpha=.5, label="always lazy")
    ax[3].plot(t, np.cumsum(sR), "C0", alpha=.5, label="always rich")
    ax[3].set_title("cumulative reward"); ax[3].legend(frameon=False, fontsize=8)
    for a_ in ax:
        a_.set_xlabel("t")
    fig.tight_layout(); return fig


def plot_stream(curves, smooth=5):
    """curves: label -> (gen_curve, core_curve, colour)."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    k = np.ones(smooth) / smooth
    for lab, (gen, core, col) in curves.items():
        ax[0].plot(np.convolve(gen, k, mode="valid"), col, label=lab)
        ax[1].plot(core, col, label=lab)
    ax[0].axhline(0.5, color="k", ls=":", lw=.8)
    ax[0].text(1, 0.51, "chance", fontsize=7)
    ax[0].set_title("winter accuracy on each NOVEL item\n(seen once, summer feedback only)")
    ax[0].set_xlabel("novel stimulus #"); ax[0].set_ylabel("accuracy")
    ax[1].set_title("winter accuracy on the recurring core set"); ax[1].set_xlabel("round")
    for a in ax:
        a.legend(frameon=False); a.set_ylim(0, 1.05)
    fig.tight_layout(); return fig


def plot_regime_blocks(log, window=25):
    """Choice and score gap across regime blocks, with boundaries marked."""
    a = np.array([1 if x == "R" else 0 for x in log["a"]], float)
    sL = np.array(log["sL"]); sR = np.array(log["sR"])
    roll = np.convolve(a, np.ones(window) / window, mode="same")
    fig, ax = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
    ax[0].plot(roll, "k", label=f"P(pick rich), {window}-step avg")
    ax[1].plot(sR - sL, "C2", label="score gap  rich - lazy")
    ax[1].axhline(0, color="k", lw=.5)
    for i, b in enumerate(log["bounds"]):
        for a_ in ax:
            a_.axvline(b, color="0.4", ls="--", lw=.8)
        ax[0].text(b + 5, 1.02, log["schedule"][i], fontsize=8, color="0.3")
    ax[0].set_ylim(-.02, 1.12); ax[0].set_ylabel("P(rich)")
    ax[1].set_ylabel("score gap"); ax[1].set_xlabel("t")
    for a_ in ax:
        a_.legend(frameon=False, fontsize=8)
    fig.tight_layout(); return fig


def plot_aba_controller(log, window=25):
    """Choice by phase, task-A retention, task-B performance."""
    a = np.array([1 if x == "R" else 0 for x in log["a"]], float)
    roll = np.convolve(a, np.ones(window) / window, mode="same")
    fig, ax = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True)
    ax[0].plot(roll, "k"); ax[0].set_ylabel("P(pick rich)"); ax[0].set_ylim(-.02, 1.05)
    ax[1].plot(log["A_ret_L"], "C1", label="lazy"); ax[1].plot(log["A_ret_R"], "C0", label="rich")
    ax[1].set_ylabel("task A retention")
    ax[2].plot(log["B_perf_L"], "C1", label="lazy"); ax[2].plot(log["B_perf_R"], "C0", label="rich")
    ax[2].set_ylabel("task B performance"); ax[2].set_xlabel("t")
    for b, ph in zip(log["bounds"], ["train A", "train B", "retest A"]):
        for a_ in ax:
            a_.axvline(b, color="0.4", ls="--", lw=.8)
        ax[0].text(b + 5, 0.9, ph, fontsize=8, color="0.3")
    for a_ in ax[1:]:
        a_.legend(frameon=False, fontsize=8); a_.set_ylim(-.03, 1.05)
    fig.suptitle(f"A-B-A with the controller in the loop (offset {log.get('offset_deg','')}deg)", y=1.0)
    fig.tight_layout(); return fig
