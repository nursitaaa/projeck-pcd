"""
Ekspor model.pt (hasil latih_model.py) ke model.onnx TANPA melatih ulang.

Di Google Colab:
    !pip install -q onnx onnxscript
    !python ekspor_onnx.py
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn

UKURAN = 48
KELAS = ["puas", "netral", "tidak_puas"]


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


def main():
    try:
        import onnx  # noqa: F401
    except ImportError:
        raise SystemExit("Paket 'onnx' belum terpasang. Jalankan: pip install onnx onnxscript")

    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    path_pt = os.path.join(folder, "model.pt")
    if not os.path.exists(path_pt):
        raise SystemExit("model.pt tidak ditemukan di '%s'. Jalankan latih_model.py dulu." % folder)

    model = CNN()
    model.load_state_dict(torch.load(path_pt, map_location="cpu"))
    model.eval()

    dummy = torch.randn(1, 1, UKURAN, UKURAN)
    onnx_path = os.path.join(folder, "model.onnx")
    try:
        torch.onnx.export(model, dummy, onnx_path, input_names=["input"], output_names=["output"],
                          opset_version=13, dynamo=False)
    except TypeError:
        torch.onnx.export(model, dummy, onnx_path, input_names=["input"], output_names=["output"],
                          opset_version=13)
    with open(os.path.join(folder, "kelas.json"), "w") as f:
        json.dump({"kelas": KELAS, "ukuran": UKURAN}, f)

    try:
        net = cv2.dnn.readNetFromONNX(onnx_path)
        net.setInput(dummy.numpy())
        beda = float(np.abs(net.forward() - model(dummy).detach().numpy()).max())
        print("Cek ONNX di OpenCV: selisih maksimum %.6f (%s)" % (beda, "OK" if beda < 1e-3 else "PERIKSA"))
    except Exception as e:
        print("Peringatan: model.onnx belum bisa diuji di OpenCV:", e)
    print("Selesai. Unduh model.onnx dan kelas.json, lalu taruh di folder yang sama dengan app.py.")


if __name__ == "__main__":
    main()
