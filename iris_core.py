# -*- coding: utf-8 -*-
"""鸢尾花识别程序 · 核心算法（纯 NumPy，不依赖深度学习框架）

网络结构 4 → 16 → 8 → 3（ReLU + Dropout 0.2 + Softmax），
Adam 优化、稀疏交叉熵、早停，与综合设计报告中的方案一致。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CLASS_CN = ("山鸢尾", "变色鸢尾", "维吉尼亚鸢尾")
CLASS_EN = ("setosa", "versicolor", "virginica")
FEATURES_CN = ("花萼长度", "花萼宽度", "花瓣长度", "花瓣宽度")
FEATURES_EN = ("sepal_length", "sepal_width", "petal_length", "petal_width")
FEATURE_RANGE = ((4.0, 8.2), (1.8, 4.6), (0.8, 7.2), (0.0, 2.7))

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "iris.csv"
MODEL_JSON = ROOT / "data" / "model.json"


# ----------------------------------------------------------------- 数据
def load_data(path: Path = DATA_CSV):
    """读取 iris.csv；文件缺失时使用内置的 150 条经典数据。"""
    if Path(path).exists():
        raw = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=str)
        X = raw[:, :4].astype(np.float64)
        labels = raw[:, 4].tolist()
        uniq = []
        for name in labels:
            if name not in uniq:
                uniq.append(name)
        y = np.array([uniq.index(n) for n in labels], dtype=np.int64)
        return X, y, uniq
    X, y = embedded_data()
    return X, y, list(CLASS_EN)


def embedded_data():
    """经典鸢尾花数据集（与 data/iris.csv 内容一致），用于文件丢失时兜底。"""
    rows = [
        (5.1, 3.5, 1.4, 0.2, 0), (4.9, 3.0, 1.4, 0.2, 0), (4.7, 3.2, 1.3, 0.2, 0),
        (4.6, 3.1, 1.5, 0.2, 0), (5.0, 3.6, 1.4, 0.2, 0), (5.4, 3.9, 1.7, 0.4, 0),
        (4.6, 3.4, 1.4, 0.3, 0), (5.0, 3.4, 1.5, 0.2, 0), (4.4, 2.9, 1.4, 0.2, 0),
        (4.9, 3.1, 1.5, 0.1, 0), (5.4, 3.7, 1.5, 0.2, 0), (4.8, 3.4, 1.6, 0.2, 0),
        (4.8, 3.0, 1.4, 0.1, 0), (4.3, 3.0, 1.1, 0.1, 0), (5.8, 4.0, 1.2, 0.2, 0),
        (5.7, 4.4, 1.5, 0.4, 0), (5.4, 3.9, 1.3, 0.4, 0), (5.1, 3.5, 1.4, 0.3, 0),
        (5.7, 3.8, 1.7, 0.3, 0), (5.1, 3.8, 1.5, 0.3, 0), (5.4, 3.4, 1.7, 0.2, 0),
        (5.1, 3.7, 1.5, 0.4, 0), (4.6, 3.6, 1.0, 0.2, 0), (5.1, 3.3, 1.7, 0.5, 0),
        (4.8, 3.4, 1.9, 0.2, 0), (5.0, 3.0, 1.6, 0.2, 0), (5.0, 3.4, 1.6, 0.4, 0),
        (5.2, 3.5, 1.5, 0.2, 0), (5.2, 3.4, 1.4, 0.2, 0), (4.7, 3.2, 1.6, 0.2, 0),
        (4.8, 3.1, 1.6, 0.2, 0), (5.4, 3.4, 1.5, 0.4, 0), (5.2, 4.1, 1.5, 0.1, 0),
        (5.5, 4.2, 1.4, 0.2, 0), (4.9, 3.1, 1.5, 0.2, 0), (5.0, 3.2, 1.2, 0.2, 0),
        (5.5, 3.5, 1.3, 0.2, 0), (4.9, 3.6, 1.4, 0.1, 0), (4.4, 3.0, 1.3, 0.2, 0),
        (5.1, 3.4, 1.5, 0.2, 0), (5.0, 3.5, 1.3, 0.3, 0), (4.5, 2.3, 1.3, 0.3, 0),
        (4.4, 3.2, 1.3, 0.2, 0), (5.0, 3.5, 1.6, 0.6, 0), (5.1, 3.8, 1.9, 0.4, 0),
        (4.8, 3.0, 1.4, 0.3, 0), (5.1, 3.8, 1.6, 0.2, 0), (4.6, 3.2, 1.4, 0.2, 0),
        (5.3, 3.7, 1.5, 0.2, 0), (5.0, 3.3, 1.4, 0.2, 0),
        (7.0, 3.2, 4.7, 1.4, 1), (6.4, 3.2, 4.5, 1.5, 1), (6.9, 3.1, 4.9, 1.5, 1),
        (5.5, 2.3, 4.0, 1.3, 1), (6.5, 2.8, 4.6, 1.5, 1), (5.7, 2.8, 4.5, 1.3, 1),
        (6.3, 3.3, 4.7, 1.6, 1), (4.9, 2.4, 3.3, 1.0, 1), (6.6, 2.9, 4.6, 1.3, 1),
        (5.2, 2.7, 3.9, 1.4, 1), (5.0, 2.0, 3.5, 1.0, 1), (5.9, 3.0, 4.2, 1.5, 1),
        (6.0, 2.2, 4.0, 1.0, 1), (6.1, 2.9, 4.7, 1.4, 1), (5.6, 2.9, 3.6, 1.3, 1),
        (6.7, 3.1, 4.4, 1.4, 1), (5.6, 3.0, 4.5, 1.5, 1), (5.8, 2.7, 4.1, 1.0, 1),
        (6.2, 2.2, 4.5, 1.5, 1), (5.6, 2.5, 3.9, 1.1, 1), (5.9, 3.2, 4.8, 1.8, 1),
        (6.1, 2.8, 4.0, 1.3, 1), (6.3, 2.5, 4.9, 1.5, 1), (6.1, 2.8, 4.7, 1.2, 1),
        (6.4, 2.9, 4.3, 1.3, 1), (6.6, 3.0, 4.4, 1.4, 1), (6.8, 2.8, 4.8, 1.4, 1),
        (6.7, 3.0, 5.0, 1.7, 1), (6.0, 2.9, 4.5, 1.5, 1), (5.7, 2.6, 3.5, 1.0, 1),
        (5.5, 2.4, 3.8, 1.1, 1), (5.5, 2.4, 3.7, 1.0, 1), (5.8, 2.7, 3.9, 1.2, 1),
        (6.0, 2.7, 5.1, 1.6, 1), (5.4, 3.0, 4.5, 1.5, 1), (6.0, 3.4, 4.5, 1.6, 1),
        (6.7, 3.1, 4.7, 1.5, 1), (6.3, 2.3, 4.4, 1.3, 1), (5.6, 3.0, 4.1, 1.3, 1),
        (5.5, 2.5, 4.0, 1.3, 1), (5.5, 2.6, 4.4, 1.2, 1), (6.1, 3.0, 4.6, 1.4, 1),
        (5.8, 2.6, 4.0, 1.2, 1), (5.0, 2.3, 3.3, 1.0, 1), (5.6, 2.7, 4.2, 1.3, 1),
        (5.7, 3.0, 4.2, 1.2, 1), (5.7, 2.9, 4.2, 1.3, 1), (6.2, 2.9, 4.3, 1.3, 1),
        (5.1, 2.5, 3.0, 1.1, 1), (5.7, 2.8, 4.1, 1.3, 1),
        (6.3, 3.3, 6.0, 2.5, 2), (5.8, 2.7, 5.1, 1.9, 2), (7.1, 3.0, 5.9, 2.1, 2),
        (6.3, 2.9, 5.6, 1.8, 2), (6.5, 3.0, 5.8, 2.2, 2), (7.6, 3.0, 6.6, 2.1, 2),
        (4.9, 2.5, 4.5, 1.7, 2), (7.3, 2.9, 6.3, 1.8, 2), (6.7, 2.5, 5.8, 1.8, 2),
        (7.2, 3.6, 6.1, 2.5, 2), (6.5, 3.2, 5.1, 2.0, 2), (6.4, 2.7, 5.3, 1.9, 2),
        (6.8, 3.0, 5.5, 2.1, 2), (5.7, 2.5, 5.0, 2.0, 2), (5.8, 2.8, 5.1, 2.4, 2),
        (6.4, 3.2, 5.3, 2.3, 2), (6.5, 3.0, 5.5, 1.8, 2), (7.7, 3.8, 6.7, 2.2, 2),
        (7.7, 2.6, 6.9, 2.3, 2), (6.0, 2.2, 5.0, 1.5, 2), (6.9, 3.2, 5.7, 2.3, 2),
        (5.6, 2.8, 4.9, 2.0, 2), (7.7, 2.8, 6.7, 2.0, 2), (6.3, 2.7, 4.9, 1.8, 2),
        (6.7, 3.3, 5.7, 2.1, 2), (7.2, 3.2, 6.0, 1.8, 2), (6.2, 2.8, 4.8, 1.8, 2),
        (6.1, 3.0, 4.9, 1.8, 2), (6.4, 2.8, 5.6, 2.1, 2), (7.2, 3.0, 5.8, 1.6, 2),
        (7.4, 2.8, 6.1, 1.9, 2), (7.9, 3.8, 6.4, 2.0, 2), (6.4, 2.8, 5.6, 2.2, 2),
        (6.3, 2.8, 5.1, 1.5, 2), (6.1, 2.6, 5.6, 1.4, 2), (7.7, 3.0, 6.1, 2.3, 2),
        (6.3, 3.4, 5.6, 2.4, 2), (6.4, 3.1, 5.5, 1.8, 2), (6.0, 3.0, 4.8, 1.8, 2),
        (6.9, 3.1, 5.4, 2.1, 2), (6.7, 3.1, 5.6, 2.4, 2), (6.9, 3.1, 5.1, 2.3, 2),
        (5.8, 2.7, 5.1, 1.9, 2), (6.8, 3.2, 5.9, 2.3, 2), (6.7, 3.3, 5.7, 2.5, 2),
        (6.7, 3.0, 5.2, 2.3, 2), (6.3, 2.5, 5.0, 1.9, 2), (6.5, 3.0, 5.2, 2.0, 2),
        (6.2, 3.4, 5.4, 2.3, 2), (5.9, 3.0, 5.1, 1.8, 2),
    ]
    arr = np.array(rows, dtype=np.float64)
    return arr[:, :4], arr[:, 4].astype(np.int64)


# ----------------------------------------------------------------- 模型
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def he_init(rng, fan_in, fan_out):
    return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))


class MLP:
    """4-16-8-3 全连接网络，纯 NumPy 前向/反向传播。"""

    def __init__(self, hidden=(16, 8), dropout=0.2, seed=42):
        self.rng = np.random.default_rng(seed)
        self.hidden = tuple(hidden)
        self.dropout = dropout
        self.W1 = he_init(self.rng, 4, hidden[0])
        self.b1 = np.zeros(hidden[0])
        self.W2 = he_init(self.rng, hidden[0], hidden[1] if len(hidden) > 1 else 8)
        self.b2 = np.zeros(hidden[1] if len(hidden) > 1 else 8)
        self.W3 = he_init(self.rng, hidden[1] if len(hidden) > 1 else 8, 3)
        self.b3 = np.zeros(3)

    # ---- 前向
    def forward(self, X, training=False):
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(z1, 0.0)
        if training and self.dropout > 0:
            mask = (self.rng.random(a1.shape) >= self.dropout) / (1.0 - self.dropout)
            a1 = a1 * mask
        else:
            mask = None
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(z2, 0.0)
        z3 = a2 @ self.W3 + self.b3
        proba = softmax(z3)
        cache = (X, z1, a1, mask, z2, a2, proba)
        return proba, cache

    def predict_proba(self, X):
        return self.forward(X, training=False)[0]

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    # ---- 一次参数更新（Adam）
    def train_step(self, X, y, lr, state):
        proba, (X_in, z1, a1, mask, z2, a2, _) = self.forward(X, training=True)
        n = X.shape[0]
        onehot = np.eye(3)[y]
        loss = float(-np.log(np.clip(proba[np.arange(n), y], 1e-12, None)).mean())

        dz3 = (proba - onehot) / n
        gW3 = a2.T @ dz3
        gb3 = dz3.sum(axis=0)
        da2 = dz3 @ self.W3.T
        dz2 = da2 * (z2 > 0)
        gW2 = a1.T @ dz2
        gb2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        if mask is not None:
            da1 = da1 * mask
        dz1 = da1 * (z1 > 0)
        gW1 = X_in.T @ dz1
        gb1 = dz1.sum(axis=0)

        grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}
        params = {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2,
                  "W3": self.W3, "b3": self.b3}
        b1, b2 = state["m"], state["v"]
        t = state["t"]
        for k, g in grads.items():
            b1[k] = 0.9 * b1[k] + 0.1 * g
            b2[k] = 0.999 * b2[k] + 0.001 * (g * g)
            mhat = b1[k] / (1 - 0.9 ** t)
            vhat = b2[k] / (1 - 0.999 ** t)
            params[k] -= lr * mhat / (np.sqrt(vhat) + 1e-8)
        return loss

    # ---- 训练
    def fit(self, X, y, epochs=300, batch_size=16, lr=0.01, patience=20,
            val_split=0.2, progress=None):
        rng = np.random.default_rng(1)
        idx = rng.permutation(len(X))
        n_val = int(round(len(X) * val_split))
        val_idx, tr_idx = idx[:n_val], idx[n_val:]
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[val_idx], y[val_idx]

        state = {"m": {k: 0.0 for k in ("W1", "b1", "W2", "b2", "W3", "b3")},
                 "v": {k: 0.0 for k in ("W1", "b1", "W2", "b2", "W3", "b3")},
                 "t": 0}
        history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        best = {"loss": float("inf"), "weights": None, "epoch": 0}
        wait = 0
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(X_tr))
            total, correct, batches = 0.0, 0, 0
            for start in range(0, len(X_tr), batch_size):
                sel = order[start:start + batch_size]
                if len(sel) < 2:
                    continue
                state["t"] += 1
                total += self.train_step(X_tr[sel], y_tr[sel], lr, state) * len(sel)
                correct += int((self.predict(X_tr[sel]) == y_tr[sel]).sum())
                batches += 1
            tr_loss = total / max(len(X_tr), 1)
            tr_acc = correct / max(len(X_tr), 1)
            proba = self.predict_proba(X_va)
            va_loss = float(-np.log(np.clip(proba[np.arange(len(y_va)),
                                                  y_va], 1e-12, None)).mean())
            va_acc = float((np.argmax(proba, axis=1) == y_va).mean())
            history["loss"].append(tr_loss)
            history["accuracy"].append(tr_acc)
            history["val_loss"].append(va_loss)
            history["val_accuracy"].append(va_acc)
            if va_loss < best["loss"] - 1e-6:
                best = {"loss": va_loss, "weights": self.state_dict(), "epoch": epoch}
                wait = 0
            else:
                wait += 1
            if progress and (epoch % 5 == 0 or epoch == epochs):
                progress(epoch, epochs, tr_loss, va_loss)
            if wait >= patience:
                break
        if best["weights"] is not None:
            self.load_state_dict(best["weights"])
        return history, best["epoch"]

    # ---- 序列化
    def state_dict(self):
        return {k: getattr(self, k).tolist() for k in ("W1", "b1", "W2", "b2", "W3", "b3")}

    def load_state_dict(self, d):
        for k, v in d.items():
            setattr(self, k, np.array(v, dtype=np.float64))


# ----------------------------------------------------------------- 工具
def standardize(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0) + 1e-8
    return (X - mean) / std, mean, std


def metrics(y_true, y_pred):
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    acc = float(np.trace(cm) / cm.sum())
    per = []
    for i in range(3):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per.append({"precision": float(prec), "recall": float(rec), "f1": float(f1),
                    "support": int(cm[i, :].sum())})
    macro = {
        "precision": float(np.mean([d["precision"] for d in per])),
        "recall": float(np.mean([d["recall"] for d in per])),
        "f1": float(np.mean([d["f1"] for d in per])),
    }
    return {"accuracy": acc, "confusion_matrix": cm.tolist(), "per_class": per, "macro": macro}


def save_model(path, model, mean, std, history, cm_stats, best_epoch, split):
    payload = {
        "weights": model.state_dict(),
        "scaler": {"mean": mean.tolist(), "std": std.tolist()},
        "history": history,
        "metrics": cm_stats,
        "best_epoch": best_epoch,
        "split": split,
        "arch": {"hidden": list(model.hidden), "dropout": model.dropout},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_model(path=MODEL_JSON):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    model = MLP(hidden=tuple(payload["arch"]["hidden"]), dropout=payload["arch"]["dropout"])
    model.load_state_dict(payload["weights"])
    mean = np.array(payload["scaler"]["mean"])
    std = np.array(payload["scaler"]["std"])
    return model, mean, std, payload


def train_pipeline(seed=42, progress=None):
    """完整流程：读数据 → 分层划分 → 标准化 → 训练 → 评估。"""
    X, y, names = load_data()
    rng = np.random.default_rng(seed)
    tr_idx, te_idx = [], []
    for c in range(3):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        cut = int(round(len(idx) * 0.8))
        tr_idx.extend(idx[:cut])
        te_idx.extend(idx[cut:])
    tr_idx, te_idx = np.array(tr_idx), np.array(te_idx)

    X_tr, mean, std = standardize(X[tr_idx])
    X_te, _, _ = standardize(X[te_idx], mean, std)
    model = MLP(seed=seed)
    history, best_epoch = model.fit(X_tr, y[tr_idx], progress=progress)
    stats = metrics(y[te_idx], model.predict(X_te))
    stats["epochs_run"] = len(history["loss"])
    stats["best_epoch"] = best_epoch
    stats["params"] = int(model.W1.size + model.b1.size + model.W2.size +
                          model.b2.size + model.W3.size + model.b3.size)
    save_model(MODEL_JSON, model, mean, std, history, stats, best_epoch,
               {"train": len(tr_idx), "test": len(te_idx)})
    return model, mean, std, stats, history
