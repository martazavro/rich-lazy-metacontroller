import numpy as np
import jax
import jax.numpy as jnp
from jax import jit, grad, vmap, jacrev


def make_xor_gaussians(n_per=200, noise=0.35, dim=2, seed=0):
    """dim>2 adds noise features."""
    rng = np.random.default_rng(seed)
    centers = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]], float)
    labels = np.array([0, 0, 1, 1])
    Xs, ys = [], []
    for c, lab in zip(centers, labels):
        pts = rng.normal(c, noise, size=(n_per, 2))
        if dim > 2:
            pts = np.concatenate([pts, rng.normal(0, noise, size=(n_per, dim - 2))], axis=1)
        Xs.append(pts); ys.append(np.full(n_per, lab))
    X = np.concatenate(Xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm], 2


def make_hierarchical_classification(n_per=120, noise=0.6, dim=30, depth=3,
                                     xor_super=True, seed=0):
    """2**depth classes, xor_super interleaves the top branches."""
    rng = np.random.default_rng(seed)
    C = 2 ** depth
    means = np.zeros((C, dim))
    for level in range(depth + 1):
        blocks = 2 ** level
        codes = rng.normal(0, 1.0 / (level + 1), size=(blocks, dim))
        for leaf in range(C):
            means[leaf] += codes[leaf // (C // blocks)]
    Xs, ys = [], []
    for leaf in range(C):
        pts = rng.normal(means[leaf], noise, size=(n_per, dim))
        lab = leaf
        if xor_super:
            hi = leaf // (C // 2); lo = leaf % (C // 2); lab = lo * 2 + hi
        Xs.append(pts); ys.append(np.full(n_per, lab))
    X = np.concatenate(Xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm], C


def split(X, y, frac=0.7, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y)); cut = int(frac * len(y))
    return X[idx[:cut]], y[idx[:cut]], X[idx[cut:]], y[idx[cut:]]



def init_params(dim, hidden, n_classes, key, init_scale=1.0):
    k1, k2 = jax.random.split(key)
    W1 = jax.random.normal(k1, (hidden, dim)) * (init_scale * np.sqrt(2.0 / dim))
    W2 = jax.random.normal(k2, (n_classes, hidden)) * (init_scale * np.sqrt(2.0 / hidden))
    return {"W1": W1, "b1": jnp.zeros(hidden), "W2": W2, "b2": jnp.zeros(n_classes)}


def _phi(z, nonlin):
    return jnp.maximum(z, 0.0) if nonlin == "relu" else jnp.tanh(z)


def hidden_rep(params, X, nonlin):
    return _phi(X @ params["W1"].T + params["b1"], nonlin)


def raw_logits(params, X, nonlin):
    return hidden_rep(params, X, nonlin) @ params["W2"].T + params["b2"]


def logits(params, base_params, X, nonlin, alpha):
    g = raw_logits(params, X, nonlin)
    if base_params is None:
        return g
    return alpha * (g - raw_logits(base_params, X, nonlin))   # centered lazy trick


def ce_loss(params, base_params, X, y, nonlin, alpha, n_classes):
    lg = logits(params, base_params, X, nonlin, alpha)
    logp = lg - jax.scipy.special.logsumexp(lg, axis=1, keepdims=True)
    return -jnp.mean(jnp.sum(jax.nn.one_hot(y, n_classes) * logp, axis=1))


def accuracy(params, base_params, X, y, nonlin, alpha):
    lg = logits(params, base_params, X, nonlin, alpha)
    return float(jnp.mean(jnp.argmax(lg, axis=1) == y))



def feature_movement(params, params0, Xp, nonlin):
    H = hidden_rep(params, Xp, nonlin); H0 = hidden_rep(params0, Xp, nonlin)
    return float(jnp.linalg.norm(H - H0) / (jnp.linalg.norm(H0) + 1e-12))


def _centered_gram(H):
    H = H - H.mean(0, keepdims=True); K = H @ H.T
    return K / (jnp.linalg.norm(K) + 1e-12)


def _target_gram(y, n_classes):
    Y = jax.nn.one_hot(y, n_classes); Y = Y - Y.mean(0, keepdims=True); K = Y @ Y.T
    return K / (jnp.linalg.norm(K) + 1e-12)


def representation_alignment(params, Xp, yp, n_classes, nonlin):
    return float(jnp.sum(_centered_gram(hidden_rep(params, Xp, nonlin)) * _target_gram(yp, n_classes)))


def weight_movement(params, params0):
    return {k: float(jnp.linalg.norm(params[k] - params0[k]) / (jnp.linalg.norm(params0[k]) + 1e-12))
            for k in params}


def empirical_ntk_alignment(params, base_params, Xp, yp, nonlin, alpha, n_classes):
    """Alignment of the empirical NTK with the label kernel (constant in the lazy regime)."""
    def f_single(p, x):
        return logits(p, base_params, x[None, :], nonlin, alpha)[0]
    J = vmap(lambda x: jacrev(f_single)(params, x))(Xp)
    Jflat = jnp.concatenate([leaf.reshape(leaf.shape[0], leaf.shape[1], -1)
                             for leaf in jax.tree_util.tree_leaves(J)], axis=2)
    ntk = jnp.einsum("icp,jcp->ij", Jflat, Jflat)
    ntk = ntk - ntk.mean(0, keepdims=True) - ntk.mean(1, keepdims=True) + ntk.mean()
    ntk = ntk / (jnp.linalg.norm(ntk) + 1e-12)
    return float(jnp.sum(ntk * _target_gram(yp, n_classes)))



def train(Xtr, ytr, Xte, yte, n_classes,
          hidden=256, nonlin="relu", knob="init", scale=1.0,
          lr=0.5, epochs=4000, seed=0,
          n_probe=80, n_snap=60, lr_compensate=True, eff_lr_cap=None):
    key = jax.random.PRNGKey(seed)
    dim = Xtr.shape[1]

    # if knob == "alpha":
    #     alpha = float(scale)
    #     params = init_params(dim, hidden, n_classes, key, init_scale=1.0)
    #     base_params = jax.tree_util.tree_map(jnp.array, params)   # frozen copy for centering
    #     eff_lr = lr / (alpha ** 2) if lr_compensate else lr
    #     if eff_lr_cap is not None:
    #         eff_lr = min(eff_lr, eff_lr_cap)
    # elif knob == "init":
    alpha = 1.0
    params = init_params(dim, hidden, n_classes, key, init_scale=scale)
    base_params = None
    eff_lr = lr
    # else:
    #     raise ValueError("knob must be 'alpha' or 'init'")

    params0 = jax.tree_util.tree_map(jnp.array, params)          # init snapshot
    Xtr_j, ytr_j = jnp.array(Xtr), jnp.array(ytr)
    Xte_j, yte_j = jnp.array(Xte), jnp.array(yte)
    rng = np.random.default_rng(seed + 7)
    pidx = rng.choice(len(Xtr), size=min(n_probe, len(Xtr)), replace=False)
    Xp, yp = jnp.array(Xtr[pidx]), jnp.array(ytr[pidx])

    loss_grad = jit(grad(ce_loss), static_argnums=(4, 6))

    @jit
    def step(params, X, y):
        g = loss_grad(params, base_params, X, y, nonlin, alpha, n_classes)
        return jax.tree_util.tree_map(lambda p, gr: p - eff_lr * gr, params, g)

    snap_at = set(np.unique(np.linspace(0, epochs, n_snap).astype(int)).tolist())
    keys = ["epoch", "train_loss", "test_loss", "train_acc", "test_acc",
            "feat_move", "rep_align", "ntk_align", "wmove_W1", "wmove_W2"]
    hist = {k: [] for k in keys}

    for ep in range(epochs + 1):
        if ep in snap_at:
            hist["epoch"].append(ep)
            hist["train_loss"].append(float(ce_loss(params, base_params, Xtr_j, ytr_j, nonlin, alpha, n_classes)))
            hist["test_loss"].append(float(ce_loss(params, base_params, Xte_j, yte_j, nonlin, alpha, n_classes)))
            hist["train_acc"].append(accuracy(params, base_params, Xtr_j, ytr_j, nonlin, alpha))
            hist["test_acc"].append(accuracy(params, base_params, Xte_j, yte_j, nonlin, alpha))
            hist["feat_move"].append(feature_movement(params, params0, Xp, nonlin))
            hist["rep_align"].append(representation_alignment(params, Xp, yp, n_classes, nonlin))
            hist["ntk_align"].append(empirical_ntk_alignment(params, base_params, Xp, yp, nonlin, alpha, n_classes))
            wm = weight_movement(params, params0)
            hist["wmove_W1"].append(wm["W1"]); hist["wmove_W2"].append(wm["W2"])
        if ep < epochs:
            params = step(params, Xtr_j, ytr_j)

    hist = {k: np.array(v) for k, v in hist.items()}
    hist["params_final"] = params
    hist["params_init"] = params0
    hist["base_params"] = base_params
    return hist



def _regime_curves(Xtr, ytr, Xte, yte, C, init_scale, lr, budgets, hidden, nonlin, max_epochs, seeds):
    trs, tes = [], []
    for s in range(seeds):
        h = train(Xtr, ytr, Xte, yte, C, hidden=hidden, nonlin=nonlin, knob="init",
                  scale=init_scale, lr=lr, epochs=max_epochs, n_snap=80, seed=s)
        trs.append(np.interp(budgets, h["epoch"], h["train_acc"]))
        tes.append(np.interp(budgets, h["epoch"], h["test_acc"]))
    return np.mean(trs, 0), np.mean(tes, 0)




