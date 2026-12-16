import os
import sys
import ctypes
import tkinter as tk
import customtkinter as ctk

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from engines.balik.shapes import SHAPES_DEFS, DELUXE_SHAPE_DEF, DELUXE_SHAPE_ID, BOARD_ROWS, BOARD_COLS, BOARD_SIZE
from engines.balik.overlay.engine import BalikStockfishEngine, GameReviewTracker, SHAPE_NAMES, FULL_BOARD
from engines.balik.overlay.vision import PassiveScreenReader

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


def make_window_click_through(hwnd):
    """Windows API: make overlay window transparent to mouse clicks (passive HUD)."""
    try:
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT)
    except Exception:
        pass


class RegionSelector(tk.Toplevel):
    """Fullscreen translucent drag-selector for one-time board/shape calibration."""
    def __init__(self, parent, prompt_text, callback):
        super().__init__(parent)
        self.callback = callback
        self.attributes("-fullscreen", True)
        self.attributes("-alpha", 0.35)
        self.attributes("-topmost", True)
        self.configure(bg="black")
        self.canvas = tk.Canvas(self, bg="black", highlightthickness=0, cursor="cross")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(
            self.winfo_screenwidth() // 2, 60,
            text=prompt_text, fill="#22c55e", font=("Segoe UI", 22, "bold")
        )
        self.start_x = self.start_y = 0
        self.rect_id = None
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Escape>", lambda e: self.destroy())

    def _on_press(self, event):
        self.start_x, self.start_y = event.x, event.y
        self.rect_id = self.canvas.create_rectangle(
            self.start_x, self.start_y, event.x, event.y, outline="#22c55e", width=3
        )

    def _on_drag(self, event):
        if self.rect_id:
            self.canvas.coords(self.rect_id, self.start_x, self.start_y, event.x, event.y)

    def _on_release(self, event):
        x1, x2 = sorted([self.start_x, event.x])
        y1, y2 = sorted([self.start_y, event.y])
        self.destroy()
        if (x2 - x1) > 15 and (y2 - y1) > 15:
            self.callback((x1, y1, x2 - x1, y2 - y1))


class BoardHighlightOverlay(tk.Toplevel):
    """Transparent click-through window that draws the recommended placement over the game."""
    def __init__(self, parent):
        super().__init__(parent)
        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.transparent_color = "#010101"
        self.configure(bg=self.transparent_color)
        self.attributes("-transparentcolor", self.transparent_color)
        self.canvas = tk.Canvas(self, bg=self.transparent_color, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.update_idletasks()
        make_window_click_through(self.winfo_id())
        self.withdraw()

    def show_recommendation(self, board_rect, best_action, shape_id):
        if not board_rect:
            return
        x, y, w, h = board_rect
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.canvas.delete("all")
        self.deiconify()

        cell_w = w / BOARD_COLS
        cell_h = h / BOARD_ROWS

        if best_action == 24:
            # Red trash warning badge across board center
            self.canvas.create_rectangle(
                w * 0.15, h * 0.35, w * 0.85, h * 0.65,
                fill="#7f1d1d", outline="#ef4444", width=4
            )
            self.canvas.create_text(
                w / 2, h / 2, text="COPE AT (PAS)", fill="#fef2f2", font=("Segoe UI", 16, "bold")
            )
        else:
            r0, c0 = divmod(best_action, BOARD_COLS)
            shape_cells = DELUXE_SHAPE_DEF if shape_id == DELUXE_SHAPE_ID else SHAPES_DEFS[shape_id]
            outline_col = "#d946ef" if shape_id == DELUXE_SHAPE_ID else "#22c55e"
            for dr, dc in shape_cells:
                r, c = r0 + dr, c0 + dc
                x1, y1 = c * cell_w + 3, r * cell_h + 3
                x2, y2 = (c + 1) * cell_w - 3, (r + 1) * cell_h - 3
                self.canvas.create_rectangle(x1, y1, x2, y2, outline=outline_col, width=4)


class StockfishOverlayApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("M2 Balik Stockfish — Pasif Overlay & Analiz")
        self.geometry("380x470")
        self.attributes("-topmost", True)

        self.engine = BalikStockfishEngine(prefer_exact_dp=True)
        self.tracker = GameReviewTracker(self.engine)
        self.reader = PassiveScreenReader()
        self.highlight = BoardHighlightOverlay(self)

        self.running_vision = False
        self.last_board = 0
        self.last_shape = None
        self.current_step = 0

        self._build_ui()

    def _build_ui(self):
        ctk.CTkLabel(self, text="M2 BALIK STOCKFISH", font=ctk.CTkFont(size=19, weight="bold")).pack(pady=(12, 2))
        ctk.CTkLabel(self, text=f"Motor: {self.engine.backend_name}", text_color="#94a3b8", font=ctk.CTkFont(size=11)).pack(pady=(0, 8))

        # Eval Bar Card
        eval_frame = ctk.CTkFrame(self, corner_radius=10)
        eval_frame.pack(fill="x", padx=14, pady=6)

        self.ev_label = ctk.CTkLabel(eval_frame, text="Beklenen Acilis (EV): 2.10", font=ctk.CTkFont(size=15, weight="bold"), text_color="#22c55e")
        self.ev_label.pack(pady=(10, 2))

        self.gold_label = ctk.CTkLabel(eval_frame, text="Altin Sandik L (<=10): %19.2  |  Hamle: 0", font=ctk.CTkFont(size=12))
        self.gold_label.pack(pady=(0, 6))

        self.eval_bar = ctk.CTkProgressBar(eval_frame, height=12)
        self.eval_bar.set(0.55)
        self.eval_bar.pack(fill="x", padx=16, pady=(0, 10))

        self.rec_label = ctk.CTkLabel(eval_frame, text="Oneri: Hazir (Kalibre et veya Baslat)", font=ctk.CTkFont(size=13, weight="bold"), text_color="#38bdf8")
        self.rec_label.pack(pady=(0, 10))

        # Controls
        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(fill="x", padx=14, pady=6)
        btn_frame.grid_columnconfigure((0, 1), weight=1)

        self.calib_btn = ctk.CTkButton(btn_frame, text="1. Kalibre Et", command=self.start_calibration)
        self.calib_btn.grid(row=0, column=0, padx=(0, 6), pady=4, sticky="ew")

        self.base_btn = ctk.CTkButton(btn_frame, text="2. Bos Tahta Tanit", command=self.calibrate_empty_board)
        self.base_btn.grid(row=0, column=1, padx=(6, 0), pady=4, sticky="ew")

        self.toggle_btn = ctk.CTkButton(btn_frame, text="Canli Okumayi Baslat", fg_color="#16a34a", hover_color="#15803d", command=self.toggle_vision)
        self.toggle_btn.grid(row=1, column=0, columnspan=2, pady=6, sticky="ew")

        self.reset_btn = ctk.CTkButton(btn_frame, text="Yeni Oyun / Sifirla", fg_color="#334155", command=self.reset_game)
        self.reset_btn.grid(row=2, column=0, padx=(0, 6), pady=4, sticky="ew")

        self.review_btn = ctk.CTkButton(btn_frame, text="Oyun Sonu Analizi", fg_color="#7c3aed", hover_color="#6d28d9", command=self.show_review)
        self.review_btn.grid(row=2, column=1, padx=(6, 0), pady=4, sticky="ew")

        # Live move log
        self.log_box = ctk.CTkTextbox(self, height=130, font=ctk.CTkFont(family="Consolas", size=11))
        self.log_box.pack(fill="both", expand=True, padx=14, pady=(6, 12))
        self._log("Hazir. Pasif ekran okuyucu (tiklama/makro icermez).")

    def _log(self, msg):
        self.log_box.insert("end", msg + "\n")
        self.log_box.see("end")

    def start_calibration(self):
        def on_board(b_rect):
            def on_shape(s_rect):
                self.reader.save_calibration(b_rect, s_rect, self.reader.empty_cell_baseline)
                self._log(f"Kalibrasyon kaydedildi! Tahta={b_rect}, Tas={s_rect}")
            RegionSelector(self, "ADIM 2/2: Gelen TAS KUTUSUNU secin (ESC iptal)", on_shape)
        RegionSelector(self, "ADIM 1/2: 4x6 BALIK TAHTASINI tam cerceve secin (ESC iptal)", on_board)

    def calibrate_empty_board(self):
        base = self.reader.capture_empty_baseline()
        if base:
            self._log(f"Bos tahta rengi kaydedildi: HSV={base}")
        else:
            self._log("Once '1. Kalibre Et' ile tahtayi secin.")

    def reset_game(self):
        self.last_board = 0
        self.last_shape = None
        self.current_step = 0
        self.tracker.reset()
        self.highlight.withdraw()
        self._log("--- Yeni oyun sifirlandi ---")

    def toggle_vision(self):
        if not self.reader.board_rect or not self.reader.shape_rect:
            self._log("Once kalibrasyon yapmalisiniz!")
            return
        self.running_vision = not self.running_vision
        if self.running_vision:
            self.toggle_btn.configure(text="Canli Okumayi Durdur", fg_color="#dc2626", hover_color="#b91c1c")
            self._log("Canli okuma basladi (10 FPS)...")
            self._poll_screen()
        else:
            self.toggle_btn.configure(text="Canli Okumayi Baslat", fg_color="#16a34a", hover_color="#15803d")
            self.highlight.withdraw()

    def _poll_screen(self):
        if not self.running_vision:
            return
        board = self.reader.read_board_bitmask()
        shape_id = self.reader.read_incoming_shape()

        # Detect if player placed a piece since last tick
        if board != self.last_board:
            if board == 0:
                self.reset_game()
            elif self.last_shape is not None and (board & self.last_board) == self.last_board:
                diff = board ^ self.last_board
                # Identify which anchor matched diff
                played_act = 24
                for a, m in self.engine.anchor_to_mask[self.last_shape].items():
                    if m == diff:
                        played_act = a
                        break
                entry = self.tracker.record_move(self.last_board, self.last_shape, self.current_step, played_act)
                self._log(f"H{entry['move_num']:02d} {entry['shape_name'][:6]} -> {entry['grade']} (Kayip: {entry['ev_loss']:.3f})")
                self.current_step += 1
            self.last_board = board

        if shape_id is not None and board != FULL_BOARD:
            self.last_shape = shape_id
            res = self.engine.evaluate_position(board, shape_id, self.current_step)
            best_act = res["best_action"]
            ev = res["best_ev"]
            gold = res["gold_L_prob"] * 100

            self.ev_label.configure(text=f"Beklenen Acilis (EV): {ev:.3f}")
            self.gold_label.configure(text=f"Altin Sandik L (<=10): %{gold:.1f}  |  Hamle: {self.current_step}")
            self.eval_bar.set(max(0.0, min(1.0, (ev - 1.0) / 2.0)))

            if best_act == 24:
                self.rec_label.configure(text=f"{SHAPE_NAMES[shape_id]} -> COPE AT (PAS)!", text_color="#ef4444")
            else:
                r, c = divmod(best_act, BOARD_COLS)
                self.rec_label.configure(text=f"{SHAPE_NAMES[shape_id]} -> Satir {r+1}, Sutun {c+1}", text_color="#22c55e")

            self.highlight.show_recommendation(self.reader.board_rect, best_act, shape_id)
        else:
            self.highlight.withdraw()

        self.after(100, self._poll_screen)

    def show_review(self):
        rep = self.tracker.summary()
        win = ctk.CTkToplevel(self)
        win.title("Stockfish Oyun Sonu Analizi")
        win.geometry("460x420")
        win.attributes("-topmost", True)

        ctk.CTkLabel(win, text=f"Dogruluk Skoru: %{rep['accuracy']:.1f}", font=ctk.CTkFont(size=22, weight="bold"), text_color="#22c55e").pack(pady=(14, 4))
        ctk.CTkLabel(win, text=f"Toplam Hamle: {rep['total_moves']}  |  Toplam EV Kaybi: {rep['total_ev_loss']:.3f}").pack(pady=(0, 8))

        box = ctk.CTkTextbox(win, font=ctk.CTkFont(family="Consolas", size=11))
        box.pack(fill="both", expand=True, padx=14, pady=10)
        if rep["total_moves"] == 0:
            box.insert("end", "Henuz kaydedilmis hamle yok.")
        else:
            for g, cnt in rep["grades"].items():
                box.insert("end", f"  {g:18s}: {cnt}\n")
            box.insert("end", "\n--- Hamle Dokumu ---\n")
            for m in rep["moves"]:
                p_str = "COP" if m["player_action"] == 24 else f"({m['player_action']//6+1},{m['player_action']%6+1})"
                b_str = "COP" if m["best_action"] == 24 else f"({m['best_action']//6+1},{m['best_action']%6+1})"
                box.insert("end", f"#{m['move_num']:02d} {m['shape_name'][:8]:8s} | Sen:{p_str:5s} | EnIyi:{b_str:5s} | {m['grade']} (-{m['ev_loss']:.3f})\n")


if __name__ == "__main__":
    app = StockfishOverlayApp()
    app.mainloop()
