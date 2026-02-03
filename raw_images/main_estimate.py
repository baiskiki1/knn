import cv2
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os
import joblib

# --- 1. Fungsi Analisis Fraktal (Box-Counting) ---
def fractal_dimension(Z):
    Z = (Z > 0)
    p = min(Z.shape)
    if p < 10: return 0
    n = 2**np.floor(np.log2(p))
    n = int(np.log2(n))
    sizes = 2**np.arange(n, 1, -1)
    counts = []
    for size in sizes:
        count = np.sum(np.add.reduceat(np.add.reduceat(Z, np.arange(0, Z.shape[0], size), axis=0),
                                       np.arange(0, Z.shape[1], size), axis=1) > 0)
        counts.append(count)
    if len(counts) < 2: return 0
    coeffs = np.polyfit(np.log(sizes), np.log(counts), 1)
    return -coeffs[0]

# --- 2. Preprocessing & Segmentasi ---
def extract_features(img_path):
    img = cv2.imread(img_path)
    if img is None: return None
    img = cv2.resize(img, (800, 600))
    blurred = cv2.GaussianBlur(img, (7, 7), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 100]), np.array([180, 75, 255]))
    kernel_open = np.ones((5,5), np.uint8)
    kernel_close = np.ones((15,15), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_mask = np.zeros_like(mask)
    if contours:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 8000:
            cv2.drawContours(final_mask, [c], -1, 255, -1)
        else:
            return None
    fd = fractal_dimension(final_mask)
    area = np.sum(final_mask == 255)
    if np.isnan(fd) or area <= 0: return None
    return fd, area, final_mask

# --- 3. Aplikasi Utama ---
class GoatAppV34:
    def __init__(self, root, csv_path, img_folder):
        self.root = root
        self.root.title("Skripsi: Estimasi Bobot Kambing (Fraktal & KNN)")
        self.root.geometry("1450x950")
        self.root.configure(bg="#f0f3f5")
        
        self.tk_orig = None
        self.tk_mask = None
        self.trained = False
        
        self.r2_test = 0
        self.csv_path = csv_path
        self.img_folder = img_folder
        self.scaler = StandardScaler()
        
        self.prepare_data()
        self.build_gui()

    def prepare_data(self):
        if not os.path.exists(self.csv_path): return
        df = pd.read_csv(self.csv_path)
        df.columns = df.columns.str.strip()
        feat, weight = [], []
        for _, row in df.iterrows():
            img_p = os.path.join(self.img_folder, row['file_name'])
            res = extract_features(img_p)
            if res:
                feat.append([res[0], res[1]])
                weight.append(row['bobot_riil'])
        
        if len(feat) >= 10:
            self.X_raw, self.y_raw = np.array(feat), np.array(weight)
            X_train, X_test, y_train, y_test = train_test_split(self.X_raw, self.y_raw, test_size=0.2, random_state=42)
            X_train_s = self.scaler.fit_transform(X_train)
            X_test_s = self.scaler.transform(X_test)
            self.model = KNeighborsRegressor(n_neighbors=5, weights='distance')
            self.model.fit(X_train_s, y_train)
            
            y_pred = self.model.predict(X_test_s)
            self.r2_test = r2_score(y_test, y_pred)
            self.mae_test = mean_absolute_error(y_test, y_pred)
            self.rmse_test = np.sqrt(mean_squared_error(y_test, y_pred))
            self.mape_test = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
            self.y_test, self.y_pred_test = y_test, y_pred
            self.trained = True

    def build_gui(self):
        # Header
        header = tk.Frame(self.root, bg="#2c3e50", pady=15)
        header.pack(fill="x")
        
        stats = f"R² Score: {self.r2_test:.4f} | MAE: {self.mae_test:.2f}kg | RMSE: {self.rmse_test:.2f}kg | MAPE: {self.mape_test:.2f}%"
        tk.Label(header, text=stats, font=("Arial", 12, "bold"), fg="white", bg="#2c3e50").pack()

        # Container Utama Gambar (Menggunakan Grid untuk presisi pixel)
        img_container = tk.Frame(self.root, bg="#f0f3f5", pady=20)
        img_container.pack()

        # --- Box Gambar Asli ---
        self.frame_orig = tk.Frame(img_container, width=640, height=480, bg="#dcdde1", highlightthickness=2, highlightbackground="#bdc3c7")
        self.frame_orig.grid(row=0, column=0, padx=20)
        self.frame_orig.grid_propagate(False) # Mengunci ukuran pixel
        
        self.lbl_orig = tk.Label(self.frame_orig, text="Original Image\n(640x480)", bg="#dcdde1", font=("Arial", 10))
        self.lbl_orig.pack(expand=True, fill="both")

        # --- Box Masking ---
        self.frame_mask = tk.Frame(img_container, width=640, height=480, bg="#2f3640", highlightthickness=2, highlightbackground="#34495e")
        self.frame_mask.grid(row=0, column=1, padx=20)
        self.frame_mask.grid_propagate(False) # Mengunci ukuran pixel
        
        self.lbl_mask = tk.Label(self.frame_mask, text="Processed Mask\n(640x480)", bg="#2f3640", fg="white", font=("Arial", 10))
        self.lbl_mask.pack(expand=True, fill="both")

        # Hasil & Kontrol
        ctrl_frame = tk.Frame(self.root, bg="#f0f3f5")
        ctrl_frame.pack(pady=10)
        
        tk.Button(ctrl_frame, text="UPLOAD GAMBAR", command=self.predict, bg="#27ae60", fg="white", font=("Arial", 12, "bold"), padx=40, pady=12).grid(row=0, column=0)
        self.lbl_res = tk.Label(ctrl_frame, text="0.00 kg", font=("Arial", 50, "bold"), fg="#e74c3c", bg="#f0f3f5")
        self.lbl_res.grid(row=0, column=1, padx=60)
        self.lbl_fd = tk.Label(ctrl_frame, text="FD: 0.0000", font=("Arial", 16), bg="#f0f3f5")
        self.lbl_fd.grid(row=0, column=2)

        # Grafik
        self.graph_frame = tk.Frame(self.root, bg="white", highlightthickness=1)
        self.graph_frame.pack(fill="both", expand=True, padx=40, pady=10)
        if self.trained: self.draw_plot()

    def draw_plot(self):
        fig, ax = plt.subplots(figsize=(12, 3), dpi=100)
        ax.scatter(self.y_test, self.y_pred_test, color='#3498db', edgecolors='k', label='Prediksi')
        ax.plot([self.y_raw.min(), self.y_raw.max()], [self.y_raw.min(), self.y_raw.max()], 'r--', lw=2, label='Ideal')
        ax.set_title("Grafik Evaluasi Model", fontsize=10)
        ax.set_xlabel("Riil (kg)"); ax.set_ylabel("Prediksi (kg)")
        ax.legend(); ax.grid(True, alpha=0.3)
        
        canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def predict(self):
        path = filedialog.askopenfilename()
        if not path: return
        res = extract_features(path)
        if res:
            fd, area, mask = res
            X_in = self.scaler.transform([[fd, area]])
            w_pred = self.model.predict(X_in)[0]
            
            # Update Gambar Asli (Resize ke 640x480)
            img_o = Image.open(path).resize((640, 480), Image.Resampling.LANCZOS)
            self.tk_orig = ImageTk.PhotoImage(img_o)
            self.lbl_orig.config(image=self.tk_orig, text="")

            # Update Gambar Mask (Resize ke 640x480)
            img_m = Image.fromarray(mask).resize((640, 480), Image.Resampling.LANCZOS)
            self.tk_mask = ImageTk.PhotoImage(img_m)
            self.lbl_mask.config(image=self.tk_mask, text="")
            
            self.lbl_res.config(text=f"{w_pred:.2f} kg")
            self.lbl_fd.config(text=f"FD: {fd:.4f}")

if __name__ == "__main__":
    root = tk.Tk()
    # Pastikan file CSV dan folder gambar sesuai
    app = GoatAppV34(root, "dataset_kambing.csv", "raw_images")
    root.mainloop()