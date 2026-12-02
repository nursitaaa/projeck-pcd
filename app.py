import base64
import csv
import json
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
from collections import Counter, deque
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

BASE = os.path.dirname(os.path.abspath(__file__))   # folder tempat app.py berada
MODEL_FILE = os.path.join(BASE, "model.onnx")
KELAS_FILE = os.path.join(BASE, "kelas.json")
LOG_FILE = os.path.join(BASE, "log_kepuasan.csv")
FOLDER_WAJAH = os.path.join(BASE, "wajah_terdaftar")   # contoh wajah orang terdaftar
UKURAN = 48

# ---- pengaturan pengenalan & pelacakan (silakan disetel) ----
UKURAN_ID = 100        # ukuran crop wajah untuk pengenalan
BATAS_KENAL = 75.0     # LBPH: makin KECIL makin mirip. Naikkan jika orang terdaftar sering jadi "Tamu"
MAKS_CONTOH = 30       # maksimum contoh wajah per orang
MIN_OBS = 3            # berapa kali terlihat sebelum nomor Tamu diberikan (menghindari nomor terbuang)
TTL_TRACK = 5.0        # detik: track dibuang jika wajah tidak terlihat selama ini
IOU_MIN = 0.2          # ambang kecocokan kotak antar frame
JENDELA_VOTE = 7       # jumlah hasil pengenalan terakhir yang dipakai untuk voting

LABEL = {"puas": "Puas", "netral": "Netral", "tidak_puas": "Tidak puas"}
WARNA_BGR = {"puas": (74, 163, 22), "netral": (11, 158, 245), "tidak_puas": (85, 29, 225)}
KOLOM_LOG = ["waktu", "loket", "orang", "id", "label", "prob"]

app = Flask(__name__)
kunci = threading.Lock()          # model ekspresi
kunci_id = threading.Lock()       # pengenal wajah
kunci_track = threading.Lock()    # pelacak
kunci_log = threading.Lock()      # file log
net = None
kelas = ["puas", "netral", "tidak_puas"]

detektor = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

pengenal = None      # LBPHFaceRecognizer (None jika belum ada yang terdaftar)
nama_id = []         # indeks label LBPH -> nama orang


# ===================== MODEL EKSPRESI =====================
def muat_model():
    global net, kelas
    if os.path.exists(KELAS_FILE):
        with open(KELAS_FILE) as f:
            kelas = json.load(f)["kelas"]
    if os.path.exists(MODEL_FILE):
        net = cv2.dnn.readNetFromONNX(MODEL_FILE)


# ===================== PENGOLAHAN CITRA =====================
def decode_gambar(data_url):
    isi = data_url.split(",", 1)[1]
    arr = np.frombuffer(base64.b64decode(isi), np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def praproses_wajah(crop_abu):
    """Resize 48x48 -> equalizeHist -> normalisasi [-1, 1] (sama dengan saat pelatihan)."""
    w = cv2.equalizeHist(cv2.resize(crop_abu, (UKURAN, UKURAN)))
    x = (w.astype(np.float32) / 255.0 - 0.5) / 0.5
    return x.reshape(1, 1, UKURAN, UKURAN)


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


def klasifikasi(blob):
    with kunci:
        net.setInput(blob)
        out = net.forward()
    return softmax(np.asarray(out).reshape(-1))


def deteksi_wajah(abu):
    return detektor.detectMultiScale(cv2.equalizeHist(abu), 1.2, 5, minSize=(60, 60))


def baca_gambar(d, maks=1000):
    frame = decode_gambar(d.get("image", ""))
    if frame is None:
        return None
    s = max(frame.shape[:2])
    if s > maks:
        f = maks / s
        frame = cv2.resize(frame, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return frame


# ===================== PENGENALAN WAJAH (LBPH) =====================
def bersih_nama(s):
    """Hanya huruf, angka, spasi, '-' dan '_' (aman dipakai sebagai nama folder)."""
    s = re.sub(r"[^\w \-]", "", str(s or ""), flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()[:30]


def wajah_id(crop_abu):
    return cv2.equalizeHist(cv2.resize(crop_abu, (UKURAN_ID, UKURAN_ID)))


def latih_pengenal():
    """Bangun ulang pengenal dari folder wajah_terdaftar/<nama>/*.png (cepat, hanya LBPH)."""
    global pengenal, nama_id
    if not hasattr(cv2, "face"):
        print("Peringatan: cv2.face tidak ada. Pasang opencv-contrib-python (bukan opencv-python).")
        pengenal, nama_id = None, []
        return
    gambar, label, daftar = [], [], []
    if os.path.isdir(FOLDER_WAJAH):
        for nama in sorted(os.listdir(FOLDER_WAJAH)):
            sub = os.path.join(FOLDER_WAJAH, nama)
            if not os.path.isdir(sub):
                continue
            n0 = len(gambar)
            for fn in sorted(os.listdir(sub)):
                im = cv2.imread(os.path.join(sub, fn), cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    gambar.append(wajah_id(im))
                    label.append(len(daftar))
            if len(gambar) > n0:
                daftar.append(nama)
    with kunci_id:
        if not gambar:
            pengenal, nama_id = None, []
            return
        p = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
        p.train(gambar, np.array(label, dtype=np.int32))
        pengenal, nama_id = p, daftar


def kenali(crop_abu):
    """Kembalikan nama jika cukup mirip dengan orang terdaftar, selain itu None."""
    with kunci_id:
        if pengenal is None:
            return None
        idx, conf = pengenal.predict(wajah_id(crop_abu))
        if conf <= BATAS_KENAL and 0 <= idx < len(nama_id):
            return nama_id[idx]
    return None


# ===================== PELACAK ORANG (tracking) =====================
class Track:
    __slots__ = ("id", "box", "terakhir", "obs", "votes", "tamu_no")

    def __init__(self, tid, box, waktu):
        self.id = tid
        self.box = box
        self.terakhir = waktu
        self.obs = 0
        self.votes = deque(maxlen=JENDELA_VOTE)   # nama terdaftar atau None
        self.tamu_no = None


sesi_state = {}   # nama sesi -> {"tracks": [...], "next_id": int, "tamu": int, "tanggal": str}


def state_baru():
    return {"tracks": [], "next_id": 1, "tamu": 0, "tanggal": datetime.now().strftime("%Y-%m-%d")}


def ambil_state(sesi):
    s = sesi_state.get(sesi)
    hari = datetime.now().strftime("%Y-%m-%d")
    if s is None or s["tanggal"] != hari:      # nomor Tamu mulai dari 1 lagi tiap hari
        s = sesi_state[sesi] = state_baru()
    return s


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    irisan = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    gabung = a[2] * a[3] + b[2] * b[3] - irisan
    return irisan / gabung if gabung > 0 else 0.0


def _kecocokan(a, b):
    """Skor kemiripan dua kotak (0 = tidak cocok). IoU + dekatnya titik pusat."""
    jarak = ((a[0] + a[2] / 2 - b[0] - b[2] / 2) ** 2 + (a[1] + a[3] / 2 - b[1] - b[3] / 2) ** 2) ** 0.5
    batas = 0.6 * max(a[2], b[2])
    iou = _iou(a, b)
    if iou < IOU_MIN and jarak >= batas:
        return 0.0
    return iou + max(0.0, 1 - jarak / batas)


def perbarui_track(state, boxes, kenal, sekarang):
    """Cocokkan deteksi frame ini dengan track yang ada. Hasil: daftar Track sejajar dengan boxes."""
    state["tracks"] = [t for t in state["tracks"] if sekarang - t.terakhir <= TTL_TRACK]
    pasangan = []
    for ti, t in enumerate(state["tracks"]):
        for di, b in enumerate(boxes):
            s = _kecocokan(t.box, b)
            if s > 0:
                pasangan.append((s, ti, di))
    pasangan.sort(reverse=True)
    hasil, dipakai = [None] * len(boxes), set()
    for s, ti, di in pasangan:
        if ti in dipakai or hasil[di] is not None:
            continue
        dipakai.add(ti)
        hasil[di] = state["tracks"][ti]
    for di, b in enumerate(boxes):
        if hasil[di] is None:
            t = Track(state["next_id"], b, sekarang)
            state["next_id"] += 1
            state["tracks"].append(t)
            hasil[di] = t
        t = hasil[di]
        t.box, t.terakhir = b, sekarang
        t.obs += 1
        t.votes.append(kenal[di])
    return hasil


def tentukan_nama(state, t, paksa):
    """Kembalikan (nama_tampil, terdaftar). Belum terdaftar -> 'Tamu N' (nomor tetap untuk track itu)."""
    hitung = Counter(v for v in t.votes if v)
    if hitung:
        nama, n = hitung.most_common(1)[0]
        if n >= 2 or len(t.votes) == 1:
            return nama, True
    if t.tamu_no is None and (t.obs >= MIN_OBS or paksa):
        state["tamu"] += 1
        t.tamu_no = state["tamu"]
    if t.tamu_no is None:
        return "Mengenali...", False
    return "Tamu %d" % t.tamu_no, False


# ===================== ANALISIS =====================
def analisis(frame, sesi=None, paksa=False):
    """
    Deteksi semua wajah, klasifikasi ekspresi, kenali nama, dan beri ID per orang.
    sesi=None -> mode tanpa ingatan (untuk foto unggahan): Tamu dinomori ulang dari 1.
    paksa=True -> langsung beri nomor Tamu tanpa menunggu MIN_OBS (dipakai saat pencatatan).
    """
    H, W = frame.shape[:2]
    abu = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    deteksi = []
    for (x, y, w, h) in deteksi_wajah(abu):
        crop = abu[y:y + h, x:x + w]
        probs = klasifikasi(praproses_wajah(crop))
        i = int(np.argmax(probs))
        deteksi.append({
            "label": kelas[i],
            "nama": LABEL.get(kelas[i], kelas[i]),          # nama ekspresi (tidak berubah)
            "prob": round(float(probs[i]), 3),
            "semua": {kelas[j]: round(float(probs[j]), 3) for j in range(len(kelas))},
            "box": [x / W, y / H, w / W, h / H],
            "_px": (int(x), int(y), int(w), int(h)),
            "_kenal": kenali(crop),
        })

    with kunci_track:
        if sesi is None:
            state, paksa = state_baru(), True
        else:
            state = ambil_state(sesi)
        tracks = perbarui_track(state, [d["box"] for d in deteksi], [d["_kenal"] for d in deteksi], time.time())
        for d, t in zip(deteksi, tracks):
            d["id"] = t.id
            d["orang"], d["terdaftar"] = tentukan_nama(state, t, paksa)

    deteksi.sort(key=lambda r: r["_px"][2] * r["_px"][3], reverse=True)
    return deteksi


def _ascii(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode() or "?"


def gambar_anotasi(frame, wajah):
    img = frame.copy()
    for r in wajah:
        x, y, w, h = r["_px"]
        warna = WARNA_BGR.get(r["label"], (255, 255, 255))
        cv2.rectangle(img, (x, y), (x + w, y + h), warna, 3)
        teks = f"{_ascii(r['orang'])} - {r['nama']} {r['prob'] * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(img, (x, max(0, y - th - 12)), (x + tw + 10, y), warna, -1)
        cv2.putText(img, teks, (x + 5, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def bersihkan(wajah):
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in wajah]


# ===================== LOG (tanpa menyimpan foto) =====================
def migrasi_log():
    """Ubah log lama (waktu,loket,label,prob) ke format baru tanpa kehilangan data."""
    if not os.path.exists(LOG_FILE):
        return
    with kunci_log:
        with open(LOG_FILE, newline="") as f:
            r = csv.DictReader(f)
            lama, baris = r.fieldnames or [], list(r)
        if lama == KOLOM_LOG:
            return
        with open(LOG_FILE, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=KOLOM_LOG, extrasaction="ignore", restval="")
            w.writeheader()
            for b in baris:
                b["orang"] = b.get("orang") or "-"
                w.writerow(b)


def catat_log(loket, daftar):
    """daftar: list of (orang, id, label, prob). Satu baris per orang."""
    waktu = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with kunci_log:
        baru = not os.path.exists(LOG_FILE)
        with open(LOG_FILE, "a", newline="") as f:
            w = csv.writer(f)
            if baru:
                w.writerow(KOLOM_LOG)
            for orang, tid, label, prob in daftar:
                w.writerow([waktu, loket, orang, tid, label, round(prob, 3)])


def baca_log():
    if not os.path.exists(LOG_FILE):
        return []
    with kunci_log:
        with open(LOG_FILE, newline="") as f:
            return list(csv.DictReader(f))


def skor(p, n, t):
    total = p + n + t
    return round((p + 0.5 * n) / total * 100, 1) if total else 0.0


# ===================== ROUTE =====================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    return jsonify(model_siap=net is not None, kelas=kelas,
                   pengenal_siap=pengenal is not None, terdaftar=len(nama_id))


@app.route("/api/analisis", methods=["POST"])
def api_analisis():
    if net is None:
        return jsonify(ok=False, pesan="Model belum ada. Jalankan latih_model.py lalu salin model.onnx ke folder aplikasi."), 400
    d = request.get_json(force=True)
    frame = baca_gambar(d)
    if frame is None:
        return jsonify(ok=False, pesan="Gambar tidak valid."), 400
    # Foto unggahan (anotasi) tidak punya ingatan antar-gambar; kamera langsung memakai sesi.
    sesi = None if d.get("anotasi") else (str(d.get("sesi") or "umum").strip()[:30] or "umum")
    wajah = analisis(frame, sesi=sesi)
    out = {"ok": True, "wajah": bersihkan(wajah)}
    if d.get("anotasi"):
        out["gambar"] = gambar_anotasi(frame, wajah)
    return jsonify(out)


@app.route("/api/catat", methods=["POST"])
def api_catat():
    if net is None:
        return jsonify(ok=False, pesan="Model belum ada."), 400
    d = request.get_json(force=True)
    frame = baca_gambar(d)
    if frame is None:
        return jsonify(ok=False, pesan="Gambar tidak valid."), 400
    sesi = str(d.get("sesi") or "umum").strip()[:30] or "umum"
    wajah = analisis(frame, sesi=sesi, paksa=True)
    if not wajah:
        return jsonify(ok=False, pesan="Wajah tidak terdeteksi. Hadap kamera dengan cahaya cukup.")
    loket = (str(d.get("loket") or "Umum")).strip()[:30] or "Umum"
    catat_log(loket, [(w["orang"], w["id"], w["label"], w["prob"]) for w in wajah])
    utama = wajah[0]   # wajah terbesar, dipertahankan agar frontend lama tetap jalan
    return jsonify(
        ok=True, label=utama["label"], nama=utama["nama"], prob=utama["prob"],
        semua=utama["semua"], loket=loket, waktu=datetime.now().strftime("%H:%M:%S"),
        orang=utama["orang"],
        orang_tercatat=[{"id": w["id"], "orang": w["orang"], "terdaftar": w["terdaftar"],
                         "label": w["label"], "nama": w["nama"], "prob": w["prob"]} for w in wajah],
    )


@app.route("/api/catat_foto", methods=["POST"])
def api_catat_foto():
    """Simpan hasil analisis foto ke riwayat survei tanpa menyimpan foto aslinya."""
    if net is None:
        return jsonify(ok=False, pesan="Model belum ada."), 400

    d = request.get_json(force=True)

    try:
        frame = baca_gambar(d)
    except Exception:
        frame = None

    if frame is None:
        return jsonify(ok=False, pesan="Gambar tidak valid."), 400

    wajah = analisis(frame, sesi=None, paksa=True)

    if not wajah:
        return jsonify(
            ok=False,
            pesan="Tidak ada wajah yang dapat dicatat."
        )

    loket = str(d.get("loket") or "Analisis Foto").strip()[:30]
    if not loket:
        loket = "Analisis Foto"

    catat_log(
        loket,
        [
            (w["orang"], w["id"], w["label"], w["prob"])
            for w in wajah
        ]
    )

    return jsonify(
        ok=True,
        jumlah=len(wajah),
        pesan=f"{len(wajah)} hasil analisis berhasil disimpan."
    )


# ---------- pendaftaran orang ----------
@app.route("/api/daftar", methods=["POST"])
def api_daftar():
    """Body: {"nama": "Budi", "images": [dataURL, ...]}  (atau "image": dataURL). Tiap gambar = satu wajah."""
    d = request.get_json(force=True)
    nama = bersih_nama(d.get("nama"))
    if not nama:
        return jsonify(ok=False, pesan="Nama wajib diisi."), 400
    if re.fullmatch(r"tamu( \d+)?", nama, flags=re.IGNORECASE):
        return jsonify(ok=False, pesan="Nama 'Tamu' dicadangkan untuk orang yang belum terdaftar."), 400
    gambar = d.get("images") or ([d["image"]] if d.get("image") else [])
    if not gambar:
        return jsonify(ok=False, pesan="Kirim minimal satu gambar wajah."), 400

    sub = os.path.join(FOLDER_WAJAH, nama)
    os.makedirs(sub, exist_ok=True)
    ada = len([f for f in os.listdir(sub) if f.endswith(".png")])
    simpan = ditolak = 0
    for g in gambar[:20]:
        if ada + simpan >= MAKS_CONTOH:
            break
        try:
            frame = baca_gambar({"image": g})
        except Exception:
            frame = None
        if frame is None:
            ditolak += 1
            continue
        abu = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kotak = deteksi_wajah(abu)
        if len(kotak) != 1:          # harus tepat satu wajah agar tidak salah orang
            ditolak += 1
            continue
        x, y, w, h = kotak[0]
        crop = cv2.resize(abu[y:y + h, x:x + w], (UKURAN_ID, UKURAN_ID))
        cv2.imwrite(os.path.join(sub, "%d_%02d.png" % (int(time.time() * 1000), simpan)), crop)
        simpan += 1

    if simpan == 0 and ada == 0:
        shutil.rmtree(sub, ignore_errors=True)
        return jsonify(ok=False, pesan="Tidak ada wajah valid. Pastikan hanya satu wajah, cahaya cukup, hadap kamera."), 400
    latih_pengenal()
    return jsonify(ok=True, nama=nama, disimpan=simpan, ditolak=ditolak, total_contoh=ada + simpan)


@app.route("/api/orang")
def api_orang():
    hasil = []
    if os.path.isdir(FOLDER_WAJAH):
        for nama in sorted(os.listdir(FOLDER_WAJAH)):
            sub = os.path.join(FOLDER_WAJAH, nama)
            if os.path.isdir(sub):
                hasil.append({"nama": nama, "contoh": len([f for f in os.listdir(sub) if f.endswith(".png")])})
    return jsonify(ok=True, orang=hasil)


@app.route("/api/orang/<nama>", methods=["DELETE"])
def api_hapus_orang(nama):
    nama = bersih_nama(nama)
    sub = os.path.join(FOLDER_WAJAH, nama)
    if not nama or not os.path.isdir(sub):
        return jsonify(ok=False, pesan="Orang tidak ditemukan."), 404
    shutil.rmtree(sub)
    latih_pengenal()
    return jsonify(ok=True)


@app.route("/api/reset_tamu", methods=["POST"])
def api_reset_tamu():
    """Kosongkan pelacak dan mulai lagi dari Tamu 1."""
    with kunci_track:
        sesi_state.clear()
    return jsonify(ok=True)


# ---------- dashboard ----------
@app.route("/api/dashboard")
def api_dashboard():
    baris = baca_log()
    kosong = lambda: {"puas": 0, "netral": 0, "tidak_puas": 0}
    hitung = kosong()
    per_jam, per_loket, per_orang = {}, {}, {}
    hari_ini = datetime.now().strftime("%Y-%m-%d")
    hari_ini_n = 0
    for b in baris:
        lb = b.get("label")
        if lb not in hitung:
            continue
        hitung[lb] += 1
        per_loket.setdefault(b.get("loket", "Umum"), kosong())[lb] += 1
        orang = b.get("orang") or "-"
        if orang != "-":
            per_orang.setdefault(orang, kosong())[lb] += 1
        if b["waktu"].startswith(hari_ini):
            hari_ini_n += 1
            jam = int(b["waktu"][11:13])
            per_jam.setdefault(jam, kosong())[lb] += 1
    total = sum(hitung.values())
    return jsonify(
        total=total, hari_ini=hari_ini_n, hitung=hitung,
        skor=skor(hitung["puas"], hitung["netral"], hitung["tidak_puas"]),
        per_jam=[{"jam": j, **v} for j, v in sorted(per_jam.items())],
        per_loket=sorted(
            [{"loket": k, "total": sum(v.values()), "skor": skor(v["puas"], v["netral"], v["tidak_puas"])}
             for k, v in per_loket.items()], key=lambda r: -r["total"]),
        per_orang=sorted(
            [{"orang": k, "total": sum(v.values()), "skor": skor(v["puas"], v["netral"], v["tidak_puas"])}
             for k, v in per_orang.items()], key=lambda r: -r["total"])[:20],
        terbaru=[{"waktu": b["waktu"], "loket": b["loket"], "label": b["label"], "orang": b.get("orang") or "-"}
                 for b in baris[-15:][::-1]],
    )


@app.route("/api/reset", methods=["POST"])
def api_reset():
    with kunci_log:
        if os.path.exists(LOG_FILE):
            os.remove(LOG_FILE)
    return jsonify(ok=True)


if __name__ == "__main__":
    muat_model()
    migrasi_log()
    latih_pengenal()
    if net is not None:
        print("Model: siap")
    else:
        print("Model: BELUM ADA")
        print("  Dicari di:", MODEL_FILE, "->", "ada" if os.path.exists(MODEL_FILE) else "TIDAK ADA")
        print("  Dicari di:", KELAS_FILE, "->", "ada" if os.path.exists(KELAS_FILE) else "TIDAK ADA")
        print("  Salin model.onnx dan kelas.json ke folder:", BASE)
    print("Orang terdaftar:", len(nama_id), nama_id)
    if "--https" in sys.argv:
        app.run(host="0.0.0.0", port=5000, ssl_context="adhoc")
    else:
        app.run(host="127.0.0.1", port=5000)