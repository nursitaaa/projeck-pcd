"""
Pelatihan CNN Ekspresi Wajah -> 3 kelas kepuasan, lalu ekspor ke ONNX.

Struktur dataset (versi folder, mis. Kaggle "msambare/fer2013"):
    fer2013/
      train/ angry disgust fear happy neutral sad surprise
      test/  angry disgust fear happy neutral sad surprise

Pemetaan 7 ekspresi -> 3 kelas kepuasan:
    happy                          -> puas
    neutral, surprise              -> netral
    angry, disgust, fear, sad      -> tidak_puas

Cara pakai:
    python latih_model.py --data fer2013 --epoch 30
Hasil: model.onnx, kelas.json, model.pt, confusion_matrix.png,
       kurva_latih.png, metrik.json
"""
import argparse
import json
import os
import random
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

UKURAN = 48
KELAS = ["puas", "netral", "tidak_puas"]
PETA = {
    "happy": "puas",
    "neutral": "netral", "surprise": "netral",
    "angry": "tidak_puas", "disgust": "tidak_puas",
    "fear": "tidak_puas", "sad": "tidak_puas",
}


# ===================== PRA-PENGOLAHAN CITRA =====================
def praproses(abu):
    """Grayscale 48x48 + histogram equalization (sama dengan di aplikasi)."""
    abu = cv2.resize(abu, (UKURAN, UKURAN))
    return cv2.equalizeHist(abu)


def muat_folder(root):
    X, y = [], []
    if not os.path.isdir(root):
        return np.zeros((0, UKURAN, UKURAN), np.uint8), np.zeros((0,), np.int64)
    for nama in os.listdir(root):
        kelas = PETA.get(nama.lower())
        folder = os.path.join(root, nama)
        if kelas is None or not os.path.isdir(folder):
            continue
        for f in os.listdir(folder):
            img = cv2.imread(os.path.join(folder, f), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            X.append(praproses(img))
            y.append(KELAS.index(kelas))
    return np.array(X, dtype=np.uint8), np.array(y, dtype=np.int64)


# ===================== DATASET + AUGMENTASI =====================
class DS(Dataset):
    def __init__(self, X, y, augment=False):
        self.X, self.y, self.augment = X, y, augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        img = np.ascontiguousarray(self.X[i])
        if self.augment:
            if random.random() < 0.5:                      # flip horizontal
                img = np.ascontiguousarray(img[:, ::-1])
            M = cv2.getRotationMatrix2D((UKURAN / 2, UKURAN / 2), random.uniform(-10, 10), 1.0)
            M[:, 2] += (random.randint(-4, 4), random.randint(-4, 4))   # rotasi + geser
            img = cv2.warpAffine(img, M, (UKURAN, UKURAN), borderMode=cv2.BORDER_REPLICATE)
            img = np.clip(img.astype(np.float32) * random.uniform(0.8, 1.2), 0, 255)  # kecerahan
        x = (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) / 0.5
        return torch.from_numpy(x).unsqueeze(0), int(self.y[i])


# ===================== MODEL CNN =====================
class CNN(nn.Module):
    def __init__(self, n_kelas=3):
        super().__init__()

        def blok(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                nn.MaxPool2d(2), nn.Dropout(0.25))

        self.fitur = nn.Sequential(blok(1, 32), blok(32, 64), blok(64, 128))   # 48->24->12->6
        self.klasifikasi = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 6 * 6, 256), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(256, n_kelas))

    def forward(self, x):
        return self.klasifikasi(self.fitur(x))


# ===================== EVALUASI =====================
def prediksi(model, loader, device):
    model.eval()
    semua_p, semua_y, total_loss = [], [], 0.0
    krit = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += krit(out, y).item() * len(y)
            semua_p.append(out.argmax(1).cpu().numpy())
            semua_y.append(y.cpu().numpy())
    p, y = np.concatenate(semua_p), np.concatenate(semua_y)
    return p, y, total_loss / max(1, len(y))


def matriks_konfusi(y, p, n=3):
    m = np.zeros((n, n), dtype=int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def simpan_konfusi(m, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(KELAS); ax.set_yticklabels(KELAS)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya"); ax.set_title("Confusion Matrix (data uji)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, m[i, j], ha="center", va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def simpan_kurva(riwayat, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(riwayat["loss_latih"], label="latih"); ax[0].plot(riwayat["loss_val"], label="validasi")
    ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend()
    ax[1].plot(riwayat["acc_latih"], label="latih"); ax[1].plot(riwayat["acc_val"], label="validasi")
    ax[1].set_title("Akurasi"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ===================== UTAMA =====================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder dataset berisi train/ dan test/")
    ap.add_argument("--epoch", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Perangkat:", device)

    print("Memuat dataset...")
    Xtr, ytr = muat_folder(os.path.join(a.data, "train"))
    Xte, yte = muat_folder(os.path.join(a.data, "test"))
    if len(Xtr) == 0:
        raise SystemExit("Dataset train kosong. Cek path --data dan struktur foldernya.")
    if len(Xte) == 0:   # tidak ada folder test -> pisahkan 15% dari train
        idx = np.random.permutation(len(Xtr)); k = int(0.15 * len(idx))
        Xte, yte = Xtr[idx[:k]], ytr[idx[:k]]
        Xtr, ytr = Xtr[idx[k:]], ytr[idx[k:]]
    # validasi 10% dari train
    idx = np.random.permutation(len(Xtr)); k = int(0.10 * len(idx))
    Xva, yva = Xtr[idx[:k]], ytr[idx[:k]]
    Xtr, ytr = Xtr[idx[k:]], ytr[idx[k:]]
    jumlah = {KELAS[i]: int((ytr == i).sum()) for i in range(3)}
    print(f"Latih {len(Xtr)} | Validasi {len(Xva)} | Uji {len(Xte)} | Sebaran latih: {jumlah}")

    bobot = len(ytr) / (3.0 * np.maximum(np.bincount(ytr, minlength=3), 1))   # atasi data tidak seimbang
    krit = nn.CrossEntropyLoss(weight=torch.tensor(bobot, dtype=torch.float32).to(device), label_smoothing=0.05)

    dl_tr = DataLoader(DS(Xtr, ytr, True), batch_size=a.batch, shuffle=True, num_workers=a.workers)
    dl_va = DataLoader(DS(Xva, yva), batch_size=a.batch, num_workers=a.workers)
    dl_te = DataLoader(DS(Xte, yte), batch_size=a.batch, num_workers=a.workers)

    model = CNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epoch)
    riwayat = {"loss_latih": [], "loss_val": [], "acc_latih": [], "acc_val": []}
    terbaik, path_pt = 0.0, os.path.join(a.out, "model.pt")

    for ep in range(1, a.epoch + 1):
        t0 = time.time(); model.train()
        benar, total, loss_sum = 0, 0, 0.0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = krit(out, y)
            loss.backward(); opt.step()
            loss_sum += loss.item() * len(y)
            benar += (out.argmax(1) == y).sum().item(); total += len(y)
        sch.step()
        p, yv, lv = prediksi(model, dl_va, device)
        acc_v = float((p == yv).mean())
        riwayat["loss_latih"].append(loss_sum / total); riwayat["acc_latih"].append(benar / total)
        riwayat["loss_val"].append(lv); riwayat["acc_val"].append(acc_v)
        tanda = ""
        if acc_v > terbaik:
            terbaik = acc_v; torch.save(model.state_dict(), path_pt); tanda = "  <- terbaik"
        print(f"Epoch {ep:02d}/{a.epoch} | loss {loss_sum/total:.3f} | acc latih {benar/total:.3f} | "
              f"acc val {acc_v:.3f} | {time.time()-t0:.0f} dtk{tanda}")

    # ---- Evaluasi akhir pada data uji ----
    model.load_state_dict(torch.load(path_pt, map_location=device))
    p, y, _ = prediksi(model, dl_te, device)
    m = matriks_konfusi(y, p)
    akurasi = float((p == y).mean())
    per_kelas = {}
    for i, k in enumerate(KELAS):
        tp = m[i, i]; pres = tp / max(1, m[:, i].sum()); rec = tp / max(1, m[i, :].sum())
        per_kelas[k] = {"presisi": round(float(pres), 3), "recall": round(float(rec), 3),
                        "f1": round(float(2 * pres * rec / max(1e-9, pres + rec)), 3)}
    print(f"\nAKURASI DATA UJI: {akurasi*100:.2f}%")
    for k, v in per_kelas.items():
        print(f"  {k:11s} presisi {v['presisi']:.2f}  recall {v['recall']:.2f}  f1 {v['f1']:.2f}")
    print("Confusion matrix:\n", m)

    simpan_konfusi(m, os.path.join(a.out, "confusion_matrix.png"))
    simpan_kurva(riwayat, os.path.join(a.out, "kurva_latih.png"))
    with open(os.path.join(a.out, "metrik.json"), "w") as f:
        json.dump({"akurasi_uji": round(akurasi, 4), "per_kelas": per_kelas, "confusion_matrix": m.tolist(),
                   "jumlah_latih": int(len(Xtr)), "jumlah_uji": int(len(Xte)), "sebaran_latih": jumlah}, f, indent=2)

    # ---- Ekspor ke ONNX (agar aplikasi cukup memakai OpenCV) ----
    model.eval().cpu()
    dummy = torch.randn(1, 1, UKURAN, UKURAN)
    onnx_path = os.path.join(a.out, "model.onnx")
    try:
        torch.onnx.export(model, dummy, onnx_path, input_names=["input"], output_names=["output"],
                          opset_version=13, dynamo=False)
    except TypeError:
        torch.onnx.export(model, dummy, onnx_path, input_names=["input"], output_names=["output"],
                          opset_version=13)
    with open(os.path.join(a.out, "kelas.json"), "w") as f:
        json.dump({"kelas": KELAS, "ukuran": UKURAN}, f)

    # ---- Cek: hasil ONNX (OpenCV) harus sama dengan PyTorch ----
    try:
        net = cv2.dnn.readNetFromONNX(onnx_path)
        net.setInput(dummy.numpy())
        beda = float(np.abs(net.forward() - model(dummy).detach().numpy()).max())
        print(f"Cek ONNX di OpenCV: selisih maksimum {beda:.6f} ({'OK' if beda < 1e-3 else 'PERIKSA'})")
    except Exception as e:
        print("Peringatan: model.onnx belum bisa diuji di OpenCV:", e)
    print("\nSelesai. Salin model.onnx dan kelas.json ke folder aplikasi (di sebelah app.py).")


if __name__ == "__main__":
    main()
