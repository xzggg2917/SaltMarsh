import math
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd


DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "cleaned_database.csv")
INPUT_FIELDS = [
    ("Latitude", "纬度"),
    ("Longitude", "经度"),
    ("MAT", "年均温"),
    ("MAP", "年降水量"),
    ("pH", "土壤pH"),
    ("Clay", "黏粒含量"),
]


class WetlandApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("生态湿地分析系统")
        self.geometry("1320x820")
        self.minsize(1180, 760)

        self.db_path = DEFAULT_DB_PATH
        self.df = pd.DataFrame()
        self.entries = {}
        self._build_style()
        self._build_ui()
        self._load_database(self.db_path)

    def _build_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 18, "bold"))
        style.configure("Header.TLabel", font=("Microsoft YaHei UI", 11, "bold"))
        style.configure("TButton", padding=6)
        style.configure("Treeview", rowheight=26, font=("Microsoft YaHei UI", 9))
        style.configure("Treeview.Heading", font=("Microsoft YaHei UI", 10, "bold"))

    def _build_ui(self):
        container = ttk.Frame(self, padding=12)
        container.pack(fill=tk.BOTH, expand=True)

        top = ttk.Frame(container)
        top.pack(fill=tk.X)
        ttk.Label(top, text="生态湿地诊断与分析系统", style="Title.TLabel").pack(anchor=tk.W)
        ttk.Label(
            top,
            text="输入湿地环境参数，查看清洗后的数据库，并生成因子雷达图",
        ).pack(anchor=tk.W, pady=(4, 0))

        body = ttk.Frame(container)
        body.pack(fill=tk.BOTH, expand=True, pady=(12, 0))

        left = ttk.Frame(body)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))

        db_box = ttk.LabelFrame(left, text="数据库", padding=10)
        db_box.pack(fill=tk.X, pady=(0, 12))
        ttk.Button(db_box, text="加载CSV数据库", command=self._choose_db).pack(fill=tk.X)
        self.db_status = ttk.Label(db_box, text="未加载")
        self.db_status.pack(anchor=tk.W, pady=(8, 0))

        input_box = ttk.LabelFrame(left, text="输入参数", padding=10)
        input_box.pack(fill=tk.X)
        for idx, (key, label) in enumerate(INPUT_FIELDS):
            row = ttk.Frame(input_box)
            row.pack(fill=tk.X, pady=4)
            ttk.Label(row, text=label, width=10).pack(side=tk.LEFT)
            var = tk.StringVar()
            ent = ttk.Entry(row, textvariable=var, width=18)
            ent.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.entries[key] = var

        btn_row = ttk.Frame(left)
        btn_row.pack(fill=tk.X, pady=12)
        ttk.Button(btn_row, text="预测与绘图", command=self._predict_and_draw).pack(fill=tk.X)
        ttk.Button(btn_row, text="清空输入", command=self._clear_inputs).pack(fill=tk.X, pady=(8, 0))

        self.result_var = tk.StringVar(value="请先输入参数并点击预测。")
        result_box = ttk.LabelFrame(left, text="结果", padding=10)
        result_box.pack(fill=tk.X)
        ttk.Label(result_box, textvariable=self.result_var, wraplength=300, justify=tk.LEFT).pack(anchor=tk.W)

        right = ttk.Frame(body)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        table_box = ttk.LabelFrame(right, text="清洗后的数据库预览", padding=8)
        table_box.pack(fill=tk.BOTH, expand=True)

        columns = ("#",) + tuple(k for k, _ in INPUT_FIELDS) + ("SOC",)
        self.tree = ttk.Treeview(table_box, columns=columns, show="headings")
        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=110, anchor=tk.CENTER)
        self.tree.column("#", width=60)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scroll = ttk.Scrollbar(table_box, orient=tk.VERTICAL, command=self.tree.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=scroll.set)

        chart_box = ttk.LabelFrame(right, text="因子影响雷达图", padding=8)
        chart_box.pack(fill=tk.BOTH, expand=False, pady=(12, 0))
        self.fig = plt.Figure(figsize=(6.8, 4.0), dpi=100)
        self.ax = self.fig.add_subplot(111, polar=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_box)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._draw_empty_chart()

    def _choose_db(self):
        path = filedialog.askopenfilename(
            title="选择清洗后的数据库CSV",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if path:
            self._load_database(path)

    def _load_database(self, path):
        try:
            if os.path.exists(path):
                self.df = pd.read_csv(path)
                self.db_path = path
                self.db_status.config(text=f"已加载: {os.path.basename(path)}")
                self._refresh_table()
            else:
                self.df = pd.DataFrame(columns=["Latitude", "Longitude", "MAT", "MAP", "pH", "Clay", "SOC"])
                self.db_status.config(text="未找到默认数据库，已进入空表模式")
                self._refresh_table()
        except Exception as exc:
            messagebox.showerror("加载失败", f"数据库读取失败：{exc}")

    def _refresh_table(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        if self.df.empty:
            return
        cols = [c for c in ["Latitude", "Longitude", "MAT", "MAP", "pH", "Clay", "SOC"] if c in self.df.columns]
        preview = self.df[cols].head(200)
        for idx, (_, row) in enumerate(preview.iterrows(), start=1):
            values = [idx] + [row.get(c, "") for c in cols]
            self.tree.insert("", tk.END, values=values)

    def _clear_inputs(self):
        for var in self.entries.values():
            var.set("")
        self.result_var.set("请先输入参数并点击预测。")
        self._draw_empty_chart()

    def _parse_inputs(self):
        values = {}
        for key, _ in INPUT_FIELDS:
            raw = self.entries[key].get().strip()
            if raw == "":
                raise ValueError(f"{key} 不能为空")
            values[key] = float(raw)
        return values

    def _predict_soc(self, values):
        if not self.df.empty and "SOC" in self.df.columns:
            return float(self.df["SOC"].mean())
        lat = values["Latitude"]
        mat = values["MAT"]
        pH = values["pH"]
        clay = values["Clay"]
        score = 80 + (abs(lat) / 2.5) - (mat * 1.2) + ((pH - 7.0) * -4.0) + (clay * 0.6)
        return round(max(score, 5.0), 2)

    def _draw_radar(self, values):
        labels = [label for _, label in INPUT_FIELDS]
        data = [values[k] for k, _ in INPUT_FIELDS]
        mins = [ -90, -180, -10, 0, 3, 0]
        maxs = [  90,  180,  35, 3000, 10, 100]
        norm = []
        for v, lo, hi in zip(data, mins, maxs):
            if hi == lo:
                norm.append(0)
            else:
                norm.append((v - lo) / (hi - lo))
        norm.append(norm[0])
        angles = [n / float(len(labels)) * 2 * math.pi for n in range(len(labels))]
        angles += angles[:1]

        self.ax.clear()
        self.ax.set_theta_offset(math.pi / 2)
        self.ax.set_theta_direction(-1)
        self.ax.set_xticks(angles[:-1])
        self.ax.set_xticklabels(labels, fontsize=10)
        self.ax.set_yticklabels([])
        self.ax.set_ylim(0, 1)
        self.ax.plot(angles, norm, linewidth=2.5, color="#2E86C1")
        self.ax.fill(angles, norm, color="#2E86C1", alpha=0.22)
        self.ax.set_title("输入参数标准化雷达图", pad=20)
        self.canvas.draw_idle()

    def _draw_empty_chart(self):
        self.ax.clear()
        self.ax.text(0.5, 0.5, "等待输入参数", ha="center", va="center", transform=self.ax.transAxes)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.canvas.draw_idle()

    def _predict_and_draw(self):
        try:
            values = self._parse_inputs()
            pred = self._predict_soc(values)
            self.result_var.set(f"预测 SOC 密度：{pred:.2f} Mg C ha⁻¹\n\n当前版本先展示清洗后数据库和输入参数雷达图，后续可接入训练好的模型。")
            self._draw_radar(values)
        except Exception as exc:
            messagebox.showerror("输入错误", str(exc))


if __name__ == "__main__":
    app = WetlandApp()
    app.mainloop()
