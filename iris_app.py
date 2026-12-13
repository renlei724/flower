# -*- coding: utf-8 -*-
"""鸢尾花识别程序（图形界面）

双击“启动程序.bat”即可运行；也可以命令行执行：python iris_app.py
命令行参数：
    --selftest   不打开界面，运行一次自检（加载/训练模型并预测几个样本）
    --train      重新训练并保存权重后退出
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import numpy as np

import iris_core as core

try:
    import tkinter as tk
    from tkinter import font as tkfont
    from tkinter import messagebox, ttk
except Exception:  # pragma: no cover - 无图形环境时只跑自检
    tk = None

APP_TITLE = "鸢尾花识别程序 · 基于深度学习的鸢尾花分类"
HEAD_BG = "#16324f"
HEAD_FG = "#ffffff"
ACCENT = "#c0392b"
CARD_BG = "#f4f7fb"
TEXT_DIM = "#5b6b7c"
CLASS_COLORS = ("#2e86de", "#27ae60", "#e67e22")


# ====================================================================== 自检
def selftest():
    print("== 鸢尾花识别程序 自检 ==")
    model, mean, std, payload = core.load_model()
    stats = payload["metrics"]
    print(f"模型: 结构 4-{'-'.join(str(h) for h in payload['arch']['hidden'])}-3，"
          f"参数 {stats['params']}，训练 {stats['epochs_run']} 轮")
    print(f"测试集准确率: {stats['accuracy'] * 100:.2f}%，宏平均 F1: {stats['macro']['f1']:.4f}")
    print("混淆矩阵:", stats["confusion_matrix"])

    cases = [
        ("典型山鸢尾", [5.1, 3.5, 1.4, 0.2], 0),
        ("典型变色鸢尾", [5.9, 3.0, 4.2, 1.5], 1),
        ("典型维吉尼亚鸢尾", [6.7, 3.0, 5.2, 2.3], 2),
        ("边界样本", [6.0, 2.7, 5.1, 1.6], None),
    ]
    ok = True
    for name, x, truth in cases:
        z = (np.array([x], dtype=float) - mean) / std
        proba = model.predict_proba(z)[0]
        idx = int(np.argmax(proba))
        line = f"{name}: {x} → {core.CLASS_CN[idx]} ({proba[idx]*100:.1f}%)"
        if truth is not None:
            line += "  ✓" if idx == truth else "  ✗"
            ok = ok and idx == truth
        print("  " + line)
    print("自检结果:", "通过" if ok else "存在不一致")
    return 0 if ok else 1


# ====================================================================== 界面
class IrisApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1180x800")
        self.root.minsize(1080, 720)
        self.bg = "#ffffff"
        self.root.configure(bg=self.bg)

        self._setup_style()
        self._load_or_train()

        self.vars = []
        for i, (cn, en, (lo, hi)) in enumerate(zip(core.FEATURES_CN, core.FEATURES_EN,
                                                   core.FEATURE_RANGE)):
            self.vars.append(tk.DoubleVar(value=[5.1, 3.5, 1.4, 0.2][i]))

        self.pred_index = -1
        self.pred_proba = np.zeros(3)
        self.truth_note = ""

        self._build_header()
        self._build_body()
        self._build_status()

        self.update_result()
        self.refresh_all()

    # ------------------------------------------------------------------ 样式
    def _setup_style(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook", background=self.bg, borderwidth=0)
        style.configure("TNotebook.Tab", font=("Microsoft YaHei UI", 10), padding=(18, 8))
        style.configure("TFrame", background=self.bg)
        style.configure("TLabel", background=self.bg, font=("Microsoft YaHei UI", 10))
        style.configure("TCheckbutton", background=self.bg)
        style.configure("Primary.TButton", font=("Microsoft YaHei UI", 11, "bold"),
                        padding=(16, 8))
        style.map("Primary.TButton",
                  background=[("active", "#1b4f72"), ("!disabled", HEAD_BG)],
                  foreground=[("!disabled", "white")])

    # ------------------------------------------------------------------ 模型
    def _load_or_train(self):
        if core.MODEL_JSON.exists():
            self.model, self.mean, self.std, self.payload = core.load_model()
        else:
            model, mean, std, stats, history = core.train_pipeline(seed=42)
            self.model, self.mean, self.std, self.payload = core.load_model()
        self.stats = self.payload["metrics"]
        self.history = self.payload["history"]
        X, y, _ = core.load_data()
        self.X_all, self.y_all = X, y
        z_all = (X - self.mean) / self.std
        self.centers = [z_all[y == c].mean(axis=0) for c in range(3)]

    def retrain(self):
        if getattr(self, "_training", False):
            return
        if not messagebox.askyesno("重新训练",
                                   "将按固定随机种子重新训练一次模型（约 1 秒），是否继续？"):
            return
        self._training = True
        self.set_status("正在重新训练模型…")

        def worker():
            try:
                model, mean, std, stats, hist = core.train_pipeline(seed=42)
                self.model, self.mean, self.std = model, mean, std
                self.model.reload = None
                self.payload = core.load_model()[3]
                self.stats = self.payload["metrics"]
                self.history = self.payload["history"]
                self.root.after(0, self._after_retrain)
            except Exception as exc:  # pragma: no cover
                self.root.after(0, lambda: messagebox.showerror("训练失败", str(exc)))
                self.root.after(0, lambda: self.set_status("训练失败"))

        threading.Thread(target=worker, daemon=True).start()

    def _after_retrain(self):
        self._training = False
        self.set_status(f"训练完成：测试集准确率 {self.stats['accuracy']*100:.2f}%")
        self.truth_note = ""
        self.update_result()
        self.refresh_all()

    # ------------------------------------------------------------------ 头部
    def _build_header(self):
        head = tk.Frame(self.root, bg=HEAD_BG, height=96)
        head.pack(fill="x")
        head.pack_propagate(False)
        tk.Label(head, text="鸢尾花识别程序", bg=HEAD_BG, fg=HEAD_FG,
                 font=("Microsoft YaHei UI", 19, "bold")).pack(anchor="w", padx=28, pady=(16, 0))
        tk.Label(head,
                 text="输入花萼与花瓣的尺寸，自动判断山鸢尾 / 变色鸢尾 / 维吉尼亚鸢尾"
                      "　·　4-16-8-3 全连接网络，纯 NumPy 实现",
                 bg=HEAD_BG, fg="#bcd3e6", font=("Microsoft YaHei UI", 10)).pack(anchor="w", padx=28)

    # ------------------------------------------------------------------ 主体
    def _build_body(self):
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True, padx=16, pady=12)

        self.tab_predict = tk.Frame(self.nb, bg=self.bg)
        self.tab_curves = tk.Frame(self.nb, bg=self.bg)
        self.tab_cm = tk.Frame(self.nb, bg=self.bg)
        self.tab_data = tk.Frame(self.nb, bg=self.bg)
        self.tab_help = tk.Frame(self.nb, bg=self.bg)

        self.nb.add(self.tab_predict, text="  识别演示  ")
        self.nb.add(self.tab_curves, text="  训练过程  ")
        self.nb.add(self.tab_cm, text="  混淆矩阵  ")
        self.nb.add(self.tab_data, text="  数据集分布  ")
        self.nb.add(self.tab_help, text="  说明  ")
        self.nb.select(0)

        self._build_predict_tab()
        self._build_curves_tab()
        self._build_cm_tab()
        self._build_data_tab()
        self._build_help_tab()

        self.nb.bind("<<NotebookTabChanged>>", lambda e: self.refresh_all(only_visible=True))
        self.root.bind("<Return>", lambda e: self.update_result())

    # ---- 识别页
    def _build_predict_tab(self):
        wrap = tk.Frame(self.tab_predict, bg=self.bg)
        wrap.pack(fill="both", expand=True, padx=6, pady=8)

        left = tk.Frame(wrap, bg=self.bg)
        left.pack(side="left", fill="y", padx=(4, 10), pady=4)

        tk.Label(left, text="① 输入花瓣/花萼尺寸（单位：厘米）", bg=self.bg,
                 font=("Microsoft YaHei UI", 11, "bold"), fg="#1b3a5c").pack(anchor="w", pady=(0, 10))

        self.scale_widgets = []
        for i, (cn, en, (lo, hi)) in enumerate(zip(core.FEATURES_CN, core.FEATURES_EN,
                                                   core.FEATURE_RANGE)):
            row = tk.Frame(left, bg=self.bg)
            row.pack(fill="x", pady=6)
            tk.Label(row, text=cn, width=8, anchor="w", bg=self.bg,
                     font=("Microsoft YaHei UI", 10)).pack(side="left")
            scale = tk.Scale(row, from_=lo, to=hi, resolution=0.1, orient="horizontal",
                             length=235, width=12, showvalue=False, bg=self.bg,
                             highlightthickness=0, troughcolor="#dbe4ee",
                             activebackground=ACCENT, sliderlength=18,
                             command=lambda v, idx=i: self._on_scale(idx, v))
            scale.pack(side="left", padx=(4, 8))
            scale.set(self.vars[i].get())
            self.scale_widgets.append(scale)
            spin = ttk.Spinbox(row, from_=lo, to=hi, increment=0.1, width=5, textvariable=self.vars[i],
                               command=self.update_result, font=("Consolas", 11))
            spin.pack(side="left")
            spin.bind("<KeyRelease>", lambda e: self.update_result())
            tk.Label(row, text="cm", bg=self.bg, fg="#8a9aab",
                     font=("Consolas", 9)).pack(side="left", padx=(6, 0))

        btns = tk.Frame(left, bg=self.bg)
        btns.pack(fill="x", pady=(16, 6))
        ttk.Button(btns, text="开 始 识 别", style="Primary.TButton",
                   command=self.update_result).pack(side="left")
        ttk.Button(btns, text="随机取一条样本", command=self.random_sample).pack(side="left", padx=10)
        ttk.Button(btns, text="重置", command=self.reset_inputs).pack(side="left")

        tip = ("提示：拖动滑条或直接输入数值后点“开始识别”；点“随机取一条样本”可对照数据集中的真实类别。",)
        tk.Label(left, text=tip[0], bg=self.bg, fg=TEXT_DIM, wraplength=460, justify="left",
                 font=("Microsoft YaHei UI", 9)).pack(anchor="w", pady=(8, 0))

        tk.Frame(left, bg="#e3eaf2", height=1).pack(fill="x", pady=(14, 10))
        tk.Label(left, text="③ 载入典型样本", bg=self.bg, fg="#1b3a5c",
                 font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w", pady=(0, 8))
        ex = tk.Frame(left, bg=self.bg)
        ex.pack(anchor="w")
        for cls in range(3):
            ttk.Button(ex, text=core.CLASS_CN[cls], width=12,
                       command=lambda c=cls: self.load_example(c)).pack(side="left", padx=(0, 8))

        s = self.stats
        tk.Label(left,
                 text=f"模型 4-16-8-3 · {s['params']} 个参数 · 测试集准确率 {s['accuracy']*100:.2f}%"
                      f"（{int(sum(s['confusion_matrix'][i][i] for i in range(3)))}/{int(sum(map(sum, s['confusion_matrix'])))} 条正确）",
                 bg=self.bg, fg="#7b8ea3", font=("Microsoft YaHei UI", 9)).pack(anchor="w", pady=(14, 0))

        right = tk.Frame(wrap, bg=CARD_BG, highlightthickness=1, highlightbackground="#dde5ee")
        right.pack(side="left", fill="both", expand=True, padx=(0, 6), pady=4)

        tk.Label(right, text="② 识别结果", bg=CARD_BG, fg="#1b3a5c",
                 font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w", padx=20, pady=(14, 0))

        self.lbl_class = tk.Label(right, text="—", bg=CARD_BG, fg=HEAD_BG,
                                  font=("Microsoft YaHei UI", 26, "bold"))
        self.lbl_class.pack(anchor="w", padx=20, pady=(6, 0))
        self.lbl_class_en = tk.Label(right, text="", bg=CARD_BG, fg=TEXT_DIM,
                                     font=("Consolas", 11))
        self.lbl_class_en.pack(anchor="w", padx=22)

        self.bar_canvas = tk.Canvas(right, bg=CARD_BG, height=150, highlightthickness=0)
        self.bar_canvas.pack(fill="x", padx=18, pady=(14, 0))
        self.bar_canvas.bind("<Configure>", lambda e: self.draw_bars())

        tk.Frame(right, bg="#dde5ee", height=1).pack(fill="x", padx=20, pady=(12, 8))
        tk.Label(right, text="判定依据：当前输入到各类别中心的距离（标准化空间，越小越接近）",
                 bg=CARD_BG, fg="#5b6b7c", font=("Microsoft YaHei UI", 9),
                 justify="left", wraplength=430).pack(anchor="w", padx=20)
        self.lbl_reason = tk.Label(right, text="", bg=CARD_BG, fg="#33414f",
                                   font=("Consolas", 10), justify="left")
        self.lbl_reason.pack(anchor="w", padx=20, pady=(4, 0))

        self.lbl_note = tk.Label(right, text="", bg=CARD_BG, fg=TEXT_DIM,
                                 font=("Microsoft YaHei UI", 9), justify="left", wraplength=430)
        self.lbl_note.pack(anchor="w", padx=20, pady=(12, 14))

    def _on_scale(self, idx, value):
        try:
            self.vars[idx].set(round(float(value), 1))
        except tk.TclError:
            return
        self.truth_note = ""
        self.update_result()

    # ---- 训练曲线页
    def _build_curves_tab(self):
        bar = tk.Frame(self.tab_curves, bg=self.bg)
        bar.pack(fill="x", padx=10, pady=(10, 0))
        tk.Label(bar, text="训练与验证曲线（真实训练记录）", bg=self.bg, fg="#1b3a5c",
                 font=("Microsoft YaHei UI", 11, "bold")).pack(side="left")
        ttk.Button(bar, text="重新训练", command=self.retrain).pack(side="right")
        self.curve_canvas = tk.Canvas(self.tab_curves, bg="white", highlightthickness=1,
                                      highlightbackground="#e1e8ef")
        self.curve_canvas.pack(fill="both", expand=True, padx=10, pady=10)
        self.curve_canvas.bind("<Configure>", lambda e: self.draw_curves())

    # ---- 混淆矩阵页
    def _build_cm_tab(self):
        wrap = tk.Frame(self.tab_cm, bg=self.bg)
        wrap.pack(fill="both", expand=True, padx=10, pady=10)
        top = tk.Frame(wrap, bg=self.bg)
        top.pack(fill="x")
        tk.Label(top, text="测试集混淆矩阵", bg=self.bg, fg="#1b3a5c",
                 font=("Microsoft YaHei UI", 11, "bold")).pack(side="left")
        self.lbl_cm = tk.Label(top, text="", bg=self.bg, fg=TEXT_DIM,
                               font=("Microsoft YaHei UI", 10))
        self.lbl_cm.pack(side="left", padx=14)
        self.cm_canvas = tk.Canvas(wrap, bg="white", highlightthickness=0)
        self.cm_canvas.pack(fill="both", expand=True, pady=(8, 0))
        self.cm_canvas.bind("<Configure>", lambda e: self.draw_cm())

    # ---- 数据分布页
    def _build_data_tab(self):
        wrap = tk.Frame(self.tab_data, bg=self.bg)
        wrap.pack(fill="both", expand=True, padx=10, pady=10)
        tk.Label(wrap, text="花瓣长度 — 花瓣宽度散点图（红点为当前输入）", bg=self.bg,
                 fg="#1b3a5c", font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w")
        self.data_canvas = tk.Canvas(wrap, bg="white", highlightthickness=1,
                                     highlightbackground="#e1e8ef")
        self.data_canvas.pack(fill="both", expand=True, pady=(8, 0))
        self.data_canvas.bind("<Configure>", lambda e: self.draw_data())

    # ---- 说明页
    def _build_help_tab(self):
        text = tk.Text(self.tab_help, wrap="word", bd=0, bg=self.bg,
                       font=("Microsoft YaHei UI", 10), padx=18, pady=14)
        text.pack(fill="both", expand=True)
        s = self.stats
        content = f"""关于本程序

这是一个可以直接运行的鸢尾花品种识别程序，配套《基于深度学习的鸢尾花识别分类》综合设计报告。
程序包含“识别演示、训练过程、混淆矩阵、数据集分布”四个页面，所有数字都来自真实训练结果。

一、怎么用
  1. 在“识别演示”页拖动四条滑条（或直接输入数值），点“开始识别”；
  2. 右侧显示预测品种、置信度和三类概率；
  3. 点“随机取一条样本”会从数据集里抽一条，方便核对预测是否正确；
  4. “训练过程”页可以点“重新训练”，按固定种子重跑一次（约 1 秒）。

二、模型与结果
  结构：4（输入）→ 16（ReLU + Dropout 0.2）→ 8（ReLU）→ 3（Softmax）
  参数：{s['params']} 个；训练 {s['epochs_run']} 轮（验证损失最佳在第 {s['best_epoch']} 轮），早停 patience = 20
  优化：Adam，学习率 0.01，批大小 16，稀疏交叉熵损失
  数据：鸢尾花数据集 150 条，按类别分层划分训练集 {self.payload['split']['train']} 条 / 测试集 {self.payload['split']['test']} 条
  测试集准确率：{s['accuracy']*100:.2f}%；宏平均精确率 {s['macro']['precision']:.3f}、召回率 {s['macro']['recall']:.3f}、F1 {s['macro']['f1']:.3f}

三、文件说明
  iris_app.py     本程序（图形界面）
  iris_core.py    数据、模型、训练与评估（纯 NumPy，无需 TensorFlow）
  data/iris.csv   鸢尾花数据集
  data/model.json 训练好的权重与指标（缺失时程序会自动重新训练）

四、常见问题
  · 双击没反应：请用“启动程序.bat”，或在命令行执行 python iris_app.py 查看报错；
  · 提示缺少 numpy：执行 pip install numpy；
  · 想换随机种子观察波动：修改 iris_core.train_pipeline(seed=...) 的取值。

提示：本界面用 Python 自带的 tkinter 绘制，不依赖任何第三方界面库。
"""
        text.insert("1.0", content)
        text.configure(state="disabled")

    # ------------------------------------------------------------------ 状态栏
    def _build_status(self):
        bar = tk.Frame(self.root, bg="#eef3f8", height=30)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)
        s = self.stats
        info = (f"模型已就绪　|　测试集准确率 {s['accuracy']*100:.2f}%　|　"
                f"{s['params']} 个参数　|　训练 {s['epochs_run']} 轮　|　纯 NumPy 实现")
        self.lbl_status = tk.Label(bar, text=info, bg="#eef3f8", fg="#44586b",
                                   font=("Microsoft YaHei UI", 9))
        self.lbl_status.pack(side="left", padx=14)
        tk.Label(bar, text="提示：按回车键也可以识别", bg="#eef3f8", fg="#7b8ea3",
                 font=("Microsoft YaHei UI", 9)).pack(side="right", padx=14)

    def set_status(self, msg):
        if hasattr(self, "lbl_status"):
            self.lbl_status.configure(text=msg)

    # ------------------------------------------------------------------ 交互
    def current_vector(self):
        try:
            return np.array([float(v.get()) for v in self.vars], dtype=float)
        except (tk.TclError, ValueError):
            return None

    def update_result(self):
        x = self.current_vector()
        if x is None:
            return
        z = (x.reshape(1, -1) - self.mean) / self.std
        proba = self.model.predict_proba(z)[0]
        idx = int(np.argmax(proba))
        self.pred_index = idx
        self.pred_proba = proba

        self.lbl_class.configure(text=core.CLASS_CN[idx],
                                 fg=CLASS_COLORS[idx] if idx < 3 else HEAD_BG)
        self.lbl_class_en.configure(text=f"{core.CLASS_EN[idx]}　置信度 {proba[idx]*100:.1f}%")
        self.draw_bars()

        z0 = z[0]
        dists = [float(np.linalg.norm(z0 - c)) for c in self.centers]
        lines = []
        for k in range(3):
            mark = "  ← 最近" if k == int(np.argmin(dists)) else ""
            lines.append(f"{core.CLASS_CN[k]}　{dists[k]:.2f}{mark}")
        self.lbl_reason.configure(text="\n".join(lines))

        self.draw_data()
        if self.truth_note:
            self.lbl_note.configure(text=self.truth_note)
        else:
            second = int(np.argsort(proba)[-2])
            self.lbl_note.configure(
                text=f"当前输入：花萼 {x[0]:.1f} × {x[1]:.1f} cm，花瓣 {x[2]:.1f} × {x[3]:.1f} cm。"
                     f"次高概率为 {core.CLASS_CN[second]}（{proba[second]*100:.1f}%）。")

    def random_sample(self):
        i = int(np.random.randint(len(self.X_all)))
        for k in range(4):
            self.vars[k].set(float(self.X_all[i, k]))
            self.scale_widgets[k].set(float(self.X_all[i, k]))
        truth = int(self.y_all[i])
        self.update_result()
        hit = "✓ 识别正确" if self.pred_index == truth else "✗ 识别错误"
        self.truth_note = (f"该样本来自数据集第 {i + 1} 条，真实类别为 {core.CLASS_CN[truth]}，"
                           f"模型预测为 {core.CLASS_CN[self.pred_index]}，{hit}。")
        self.lbl_note.configure(text=self.truth_note)

    def reset_inputs(self):
        defaults = [5.1, 3.5, 1.4, 0.2]
        for k in range(4):
            self.vars[k].set(defaults[k])
            self.scale_widgets[k].set(defaults[k])
        self.truth_note = ""
        self.update_result()

    def load_example(self, cls):
        """载入某一类别的平均特征值，作为演示用的典型样本。"""
        idx = np.where(self.y_all == cls)[0]
        values = np.round(self.X_all[idx].mean(axis=0), 1)
        for k in range(4):
            self.vars[k].set(float(values[k]))
            self.scale_widgets[k].set(float(values[k]))
        self.update_result()
        hit = "✓ 识别正确" if self.pred_index == cls else "✗ 识别错误"
        self.truth_note = (f"已载入{core.CLASS_CN[cls]}的平均特征值"
                           f"（花萼 {values[0]:.1f}×{values[1]:.1f}，花瓣 {values[2]:.1f}×{values[3]:.1f}），"
                           f"模型预测为{core.CLASS_CN[self.pred_index]}，{hit}。")
        self.lbl_note.configure(text=self.truth_note)

    def refresh_all(self, only_visible=False):
        if not only_visible:
            self.draw_bars()
            self.draw_curves()
            self.draw_cm()
            self.draw_data()
            return
        current = self.nb.index(self.nb.select())
        if current == 0:
            self.draw_bars()
            self.draw_data()
        elif current == 1:
            self.draw_curves()
        elif current == 2:
            self.draw_cm()
        elif current == 3:
            self.draw_data()

    # ------------------------------------------------------------------ 绘制
    def draw_bars(self):
        c = self.bar_canvas
        c.delete("all")
        w = max(c.winfo_width(), 320)
        h = max(c.winfo_height(), 140)
        label_w = 96
        bar_x0 = label_w + 8
        bar_x1 = w - 58
        row_h = h / 3.0
        for i in range(3):
            y0 = i * row_h + row_h * 0.22
            y1 = y0 + row_h * 0.5
            c.create_text(6, (y0 + y1) / 2, text=core.CLASS_CN[i], anchor="w",
                          font=("Microsoft YaHei UI", 9), fill="#33414f")
            c.create_rectangle(bar_x0, y0, bar_x1, y1, fill="#e6edf5", outline="")
            p = float(self.pred_proba[i])
            x_end = bar_x0 + (bar_x1 - bar_x0) * p
            color = CLASS_COLORS[i] if i == self.pred_index else "#9fb3c8"
            c.create_rectangle(bar_x0, y0, max(x_end, bar_x0 + 1), y1, fill=color, outline="")
            c.create_text(bar_x1 + 8, (y0 + y1) / 2, text=f"{p*100:5.1f}%", anchor="w",
                          font=("Consolas", 10), fill="#33414f")

    def draw_curves(self):
        c = self.curve_canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 60 or h < 60:
            return
        hist = self.history
        loss = hist["loss"]
        val_loss = hist["val_loss"]
        acc = hist["accuracy"]
        val_acc = hist["val_accuracy"]
        n = len(loss)
        pad_l, pad_r, pad_t, pad_b = 56, 20, 26, 38
        gap = 34
        panel_w = (w - pad_l - pad_r - gap) / 2
        ph = h - pad_t - pad_b
        base_y = pad_t + ph

        def draw_panel(x0, series, title, y_max, y_min, colors, labels, fmt):
            c.create_text(x0 + panel_w / 2, 12, text=title,
                          font=("Microsoft YaHei UI", 10, "bold"), fill="#1b3a5c")
            # 坐标轴
            c.create_line(x0, pad_t, x0, base_y, fill="#8fa3b7")
            c.create_line(x0, base_y, x0 + panel_w, base_y, fill="#8fa3b7")
            # 网格与刻度
            for k in range(5):
                y = base_y - ph * k / 4.0
                c.create_line(x0, y, x0 + panel_w, y, fill="#e8eef4")
                val = y_min + (y_max - y_min) * k / 4.0
                c.create_text(x0 - 8, y, text=fmt(val), anchor="e",
                              font=("Consolas", 8), fill="#6b7d8f")
            for k in range(5):
                ep = int(round((n - 1) * k / 4.0))
                x = x0 + panel_w * ep / max(n - 1, 1)
                c.create_text(x, base_y + 14, text=str(ep + 1),
                              font=("Consolas", 8), fill="#6b7d8f")
            c.create_text(x0 + panel_w / 2, base_y + 28, text="训练轮数 (epoch)",
                          font=("Microsoft YaHei UI", 9), fill="#6b7d8f")
            for si, (ser, color) in enumerate(zip(series, colors)):
                pts = []
                for i, v in enumerate(ser):
                    x = x0 + panel_w * i / max(n - 1, 1)
                    y = base_y - ph * (v - y_min) / (y_max - y_min)
                    pts.extend([x, max(pad_t, min(base_y, y))])
                if len(pts) >= 4:
                    c.create_line(*pts, fill=color, width=2, smooth=False)
                c.create_text(x0 + 12 + si * 104, pad_t - 10, text=labels[si],
                              anchor="w", font=("Microsoft YaHei UI", 8), fill=color)

        loss_max = float(np.ceil(max(max(loss), max(val_loss)) * 10) / 10)
        draw_panel(pad_l, (loss, val_loss), "损失曲线", loss_max,
                   0.0, (HEAD_BG, ACCENT), ("训练损失", "验证损失"), lambda v: f"{v:.2f}")
        draw_panel(pad_l + panel_w + gap, (acc, val_acc), "准确率曲线", 1.0,
                   0.4, (HEAD_BG, ACCENT), ("训练准确率", "验证准确率"), lambda v: f"{v*100:.0f}%")

    def draw_cm(self):
        c = self.cm_canvas
        c.delete("all")
        cm = np.array(self.stats["confusion_matrix"])
        w, h = c.winfo_width(), c.winfo_height()
        if w < 80 or h < 80:
            return
        self.lbl_cm.configure(text=f"测试集 {int(cm.sum())} 条，正确 {int(np.trace(cm))} 条，"
                                   f"准确率 {self.stats['accuracy']*100:.2f}%")
        size = min(w - 200, h - 120)
        x0 = 150 + (w - 200 - size) / 2
        y0 = 56 + (h - 120 - size) / 2
        cell = size / 3.0
        vmax = max(int(cm.max()), 1)
        for i in range(3):
            c.create_text(x0 - 14, y0 + cell * (i + 0.5), text=core.CLASS_CN[i], anchor="e",
                          font=("Microsoft YaHei UI", 10), fill="#33414f")
            c.create_text(x0 + cell * (i + 0.5), y0 + size + 26, text=core.CLASS_CN[i],
                          font=("Microsoft YaHei UI", 10), fill="#33414f")
        c.create_text(x0 - 14, y0 + size + 26, text="真实＼预测", anchor="e",
                      font=("Microsoft YaHei UI", 8), fill="#7b8ea3")
        c.create_text(x0 + size / 2, y0 + size + 48, text="预测类别",
                      font=("Microsoft YaHei UI", 9), fill="#7b8ea3")
        for i in range(3):
            for j in range(3):
                v = int(cm[i, j])
                ratio = v / vmax
                r = int(250 + (28 - 250) * ratio * 0.92)
                g = int(252 + (84 - 252) * ratio * 0.92)
                b = int(256 + (128 - 256) * ratio * 0.92)
                fill = f"#{max(0, r):02x}{max(0, g):02x}{max(0, min(255, b)):02x}"
                cx0, cy0 = x0 + cell * j, y0 + cell * i
                c.create_rectangle(cx0 + 2, cy0 + 2, cx0 + cell - 2, cy0 + cell - 2,
                                   fill=fill, outline="white", width=2)
                c.create_text(cx0 + cell / 2, cy0 + cell / 2, text=str(v),
                              font=("Consolas", 24, "bold"),
                              fill="white" if ratio > 0.55 else "#1b3a5c")

    def draw_data(self):
        c = self.data_canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 80 or h < 80:
            return
        pad_l, pad_r, pad_t, pad_b = 62, 24, 28, 46
        pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
        xmin, xmax = 0.6, 7.2
        ymin, ymax = -0.1, 2.7

        def sx(v):
            return pad_l + pw * (v - xmin) / (xmax - xmin)

        def sy(v):
            return pad_t + ph * (1 - (v - ymin) / (ymax - ymin))

        for k in range(7):
            v = 1 + k
            c.create_line(sx(v), pad_t, sx(v), pad_t + ph, fill="#eef3f8")
            c.create_text(sx(v), pad_t + ph + 14, text=str(v),
                          font=("Consolas", 8), fill="#6b7d8f")
        for k in range(6):
            v = 0.5 * k
            c.create_line(pad_l, sy(v), pad_l + pw, sy(v), fill="#eef3f8")
            c.create_text(pad_l - 8, sy(v), text=f"{v:.1f}", anchor="e",
                          font=("Consolas", 8), fill="#6b7d8f")
        c.create_line(pad_l, pad_t, pad_l, pad_t + ph, fill="#8fa3b7")
        c.create_line(pad_l, pad_t + ph, pad_l + pw, pad_t + ph, fill="#8fa3b7")
        c.create_text(pad_l + pw / 2, pad_t + ph + 30, text="花瓣长度 / cm",
                      font=("Microsoft YaHei UI", 9), fill="#6b7d8f")
        c.create_text(14, pad_t + ph / 2, text="花瓣宽度 / cm", angle=90,
                      font=("Microsoft YaHei UI", 9), fill="#6b7d8f")

        for cls in range(3):
            idx = np.where(self.y_all == cls)[0]
            for i in idx:
                c.create_oval(sx(self.X_all[i, 2]) - 3.2, sy(self.X_all[i, 3]) - 3.2,
                              sx(self.X_all[i, 2]) + 3.2, sy(self.X_all[i, 3]) + 3.2,
                              fill=CLASS_COLORS[cls], outline="white", width=0.6)
        for cls in range(3):
            c.create_oval(pad_l + 10 + cls * 92, 6, pad_l + 20 + cls * 92, 16,
                          fill=CLASS_COLORS[cls], outline="")
            c.create_text(pad_l + 24 + cls * 92, 11, text=core.CLASS_CN[cls], anchor="w",
                          font=("Microsoft YaHei UI", 8), fill="#33414f")

        x = self.current_vector()
        if x is not None:
            px, py = sx(float(x[2])), sy(float(x[3]))
            c.create_line(px - 9, py, px + 9, py, fill=ACCENT, width=2)
            c.create_line(px, py - 9, px, py + 9, fill=ACCENT, width=2)
            c.create_oval(px - 11, py - 11, px + 11, py + 11, outline=ACCENT, width=1.5)


def main():
    if tk is None:
        print("当前环境没有 tkinter，无法打开图形界面；可执行 python iris_app.py --selftest 检查模型。")
        return 2
    root = tk.Tk()
    try:
        IrisApp(root)
    except Exception as exc:  # pragma: no cover
        import traceback
        traceback.print_exc()
        messagebox.showerror("启动失败", f"程序初始化失败：{exc}")
        raise
    auto = os.environ.get("IRIS_APP_AUTOCLOSE")
    if auto:
        root.after(int(auto), root.destroy)
    root.mainloop()
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--selftest" in args:
        sys.exit(selftest())
    if "--train" in args:
        m, mean, std, stats, hist = core.train_pipeline(seed=42)
        print(f"已重新训练并保存：准确率 {stats['accuracy']*100:.2f}%，"
              f"轮数 {stats['epochs_run']}，参数 {stats['params']}")
        sys.exit(0)
    sys.exit(main())
