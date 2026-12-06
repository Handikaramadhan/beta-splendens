"""Klasifikasi jantan dan betina ikan cupang dari foto tampak samping."""

import argparse
import base64
import csv
import json
import math
import os
import sys
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile, TemporaryDirectory

import cv2
import joblib
import numpy as np
import sklearn
from filelock import FileLock, Timeout
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


LANDMARKS = (
    ("moncong", "Ujung moncong"),
    ("pangkal_ekor", "Pangkal ekor, tempat badan berakhir"),
    ("ujung_ekor", "Ujung terjauh sirip ekor"),
    ("pangkal_ventral", "Pangkal sirip ventral, di bawah bagian depan badan"),
    ("ujung_ventral", "Ujung helai sirip ventral yang sama"),
    ("pangkal_anal", "Pangkal jari terpanjang sirip anal"),
    ("ujung_anal", "Ujung jari sirip anal yang sama"),
    ("punggung_perut", "Batas atas badan, sejajar dengan bagian perut terdalam"),
    ("bawah_perut", "Batas bawah badan di bagian perut terdalam"),
)
MEASUREMENTS = (
    ("rasio_ekor", "Ekor", "pangkal_ekor", "ujung_ekor", (60, 235, 255)),
    ("rasio_ventral", "Ventral", "pangkal_ventral", "ujung_ventral", (255, 220, 80)),
    ("rasio_anal", "Anal", "pangkal_anal", "ujung_anal", (235, 130, 255)),
    ("rasio_tinggi_perut", "Tinggi perut", "punggung_perut", "bawah_perut", (115, 245, 140)),
)
FEATURES = tuple(item[0] for item in MEASUREMENTS)
HOG_FEATURES = "hog-grabcut-grayscale-mirrored-128x96-v2"
HOG_SIZE = (128, 96)
HOG = cv2.HOGDescriptor(HOG_SIZE, (16, 16), (8, 8), (8, 8), 9)
BACKGROUND_GRAY = 127
LABELS = ("betina", "jantan")
PHOTO_FIELDS = ("filename", "fish_id", "label", "varietas")
CSV_FIELDS = (*PHOTO_FIELDS, "sumber", "author", "lisensi", "landmarks")
MODEL_VERSION = 1
SEED = 42
PROJECT_DIR = Path(__file__).resolve().parent
FINAL_OUTPUT = PROJECT_DIR / "hasil" / "final"


def read_image(path):
    data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Foto tidak bisa dibaca: {path}")
    return image


def write_image(path, image):
    path = Path(path)
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Gunakan ekstensi .png, .jpg, atau .jpeg untuk gambar keluaran.")
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise ValueError(f"Gambar keluaran tidak bisa dibuat: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def fit_preview(image, max_width=940, max_height=540):
    height, width = image.shape[:2]
    scale = min(1.0, max_width / width, max_height / height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def segment_image(image, box):
    x, y, width, height = box
    rows, columns = image.shape[:2]
    if x < 0 or y < 0 or width < 3 or height < 3 or x + width > columns or y + height > rows:
        raise ValueError("Kotak segmentasi harus berada di dalam foto dengan lebar dan tinggi minimal 3 piksel.")
    if width * height == rows * columns:
        raise ValueError("Sisakan area latar di luar kotak segmentasi.")
    mask = np.zeros((rows, columns), dtype=np.uint8)
    return grabcut_mask(image, mask, box, cv2.GC_INIT_WITH_RECT)


def grabcut_mask(image, mask, box, mode):
    background = np.zeros((1, 65), dtype=np.float64)
    foreground = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(image, mask, box, background, foreground, 5, mode)
    visible = np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD])
    if not visible.any():
        raise ValueError("GrabCut tidak menemukan objek. Coba kotak yang lebih rapat atau foto berlatar polos.")
    return visible.astype(np.uint8) * 255


def largest_component(mask):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    component = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    return (labels == component).astype(np.uint8) * 255


def isolate_fish(image):
    # Langkah 1. Praproses mengecilkan foto secara proporsional agar segmentasi lebih ringan.
    photo = fit_preview(image, 380, 280)
    height, width = photo.shape[:2]
    short_side = min(height, width)
    if short_side < 16:
        raise ValueError("Foto terlalu kecil untuk segmentasi. Gunakan foto cupang tampak samping.")

    # Langkah 2. GrabCut memakai piksel di luar kotak awal sebagai contoh latar.
    # Komponen terhubung terbesar dipakai sebagai perkiraan objek ikan.
    margin = max(2, round(short_side * 0.045))
    cv2.setRNGSeed(42)
    mask = largest_component(segment_image(photo, (margin, margin, width - 2 * margin, height - 2 * margin)))

    # Mask awal yang terlalu luas bisa mencakup pantulan. Kotak lebih rapat membatasi
    # objek awal, lalu GrabCut menilai kembali piksel di sekitar sirip.
    if np.count_nonzero(mask) > mask.size * 0.60:
        inset = max(margin + 1, round(short_side * 0.10))
        tight = largest_component(segment_image(photo, (inset, inset, width - 2 * inset, height - 2 * inset)))
        core = cv2.erode(tight, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        radius = max(3, round(short_side * 0.08))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        nearby = cv2.dilate(tight, kernel)
        seeds = np.full(tight.shape, cv2.GC_BGD, dtype=np.uint8)
        seeds[nearby > 0] = cv2.GC_PR_BGD
        seeds[tight > 0] = cv2.GC_PR_FGD
        seeds[core > 0] = cv2.GC_FGD
        mask = largest_component(grabcut_mask(photo, seeds, None, cv2.GC_INIT_WITH_MASK))

    coverage = np.count_nonzero(mask) / mask.size
    x, y, fish_width, fish_height = cv2.boundingRect(mask)
    if not 0.01 <= coverage <= 0.85 or min(fish_width, fish_height) < 8:
        raise ValueError("Ikan sulit dipisahkan. Coba foto satu ikan dengan latar polos dan ruang di sekelilingnya.")

    # Potong area ikan dan isi latar dengan abu-abu agar pola akuarium tidak masuk ke fitur HOG.
    bounds = np.s_[y:y + fish_height, x:x + fish_width]
    padding = max(2, round(max(fish_width, fish_height) * 0.06))
    object_mask = mask[bounds]
    cutout = np.where(object_mask[..., None] > 0, photo[bounds], BACKGROUND_GRAY)
    padded_image = cv2.copyMakeBorder(
        cutout, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=(BACKGROUND_GRAY,) * 3,
    )
    padded_mask = cv2.copyMakeBorder(object_mask, padding, padding, padding, padding, cv2.BORDER_CONSTANT)
    return padded_image, padded_mask


def hog_views(image):
    # Langkah 3. Ekstraksi fitur HOG merangkum arah tepi badan dan sirip pada citra grayscale.
    # Penambahan piksel tepi memenuhi ukuran 128 × 96 sambil menjaga proporsi ikan.
    width, height = HOG_SIZE
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = min(width / gray.shape[1], height / gray.shape[0])
    resized_width = max(1, round(gray.shape[1] * scale))
    resized_height = max(1, round(gray.shape[0] * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (resized_width, resized_height), interpolation=interpolation)
    pad_width = width - resized_width
    pad_height = height - resized_height
    left, top = pad_width // 2, pad_height // 2
    prepared = cv2.copyMakeBorder(
        resized, top, pad_height - top, left, pad_width - left, cv2.BORDER_REPLICATE,
    )

    original = HOG.compute(prepared).ravel()
    mirrored = HOG.compute(cv2.flip(prepared, 1)).ravel()
    return original, mirrored, (left, top, resized_width, resized_height)


def image_features(image):
    original, mirrored, _ = hog_views(image)
    # Rata-rata fitur normal dan cermin mengurangi pengaruh arah hadap ikan.
    return (original + mirrored) / 2


def hog_region_scores(original, mirrored, weights, photo_area):
    stride_x, stride_y = HOG.blockStride
    block_width, block_height = HOG.blockSize
    columns = (HOG_SIZE[0] - block_width) // stride_x + 1
    rows = (HOG_SIZE[1] - block_height) // stride_y + 1

    # OpenCV mengurutkan blok per kolom. Balik kembali posisi blok dari fitur cermin.
    original_blocks = (weights * original).reshape(columns, rows, -1).sum(axis=2).T
    mirrored_blocks = (weights * mirrored).reshape(columns, rows, -1).sum(axis=2).T[:, ::-1]
    block_scores = (original_blocks + mirrored_blocks) / 2

    left, top, width, height = photo_area
    center_x = np.arange(columns) * stride_x + block_width // 2
    center_y = np.arange(rows) * stride_y + block_height // 2
    region_x = np.clip((center_x - left) * 3 // width, 0, 2)
    region_y = np.clip((center_y - top) * 3 // height, 0, 2)
    scores = np.zeros((3, 3))
    np.add.at(scores, (region_y[:, None], region_x[None, :]), block_scores)
    return scores


def add_panel(image, title, lines, *, center_photo=False):
    height, width = image.shape[:2]
    canvas_shape = (height + 58 + 25 * len(lines), max(width, 780), 3)
    panel = np.full(canvas_shape, (29, 34, 39), dtype=np.uint8)
    left = (panel.shape[1] - width) // 2 if center_photo else 0
    panel[:height, left:left + width] = image
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(panel, title, (16, height + 30), font, 0.67, (255, 255, 255), 1, cv2.LINE_AA)
    for index, (line, color) in enumerate(lines):
        location = (16, height + 57 + index * 25)
        cv2.putText(panel, line, location, font, 0.55, color, 1, cv2.LINE_AA)
    return panel


def automatic_prediction_overlay(image, mask, label, scores, bias):
    preview = fit_preview(image)
    height, width = preview.shape[:2]
    female, male, neutral = (195, 228, 102), (114, 178, 255), (210, 216, 225)
    colors = np.where(scores[..., None] < 0, female, male)
    colors = np.where(scores[..., None] == 0, neutral, colors)
    strongest = np.abs(scores).max()
    strength = np.abs(scores) / strongest if strongest else np.zeros_like(scores)

    # Use the same grid and color scale on the photo and in the score table.
    size = (width, height)
    tint = cv2.resize(colors.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST_EXACT)
    visible = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST_EXACT) > 0
    opacity = (cv2.resize(strength * 0.28, size, interpolation=cv2.INTER_NEAREST_EXACT) * visible)[..., None]
    marked = np.rint(preview * (1 - opacity) + tint * opacity).astype(np.uint8)
    for boundary in (1, 2):
        x, y = round(boundary * width / 3), round(boundary * height / 3)
        cv2.line(marked, (x, 0), (x, height - 1), (50, 56, 64), 1, cv2.LINE_AA)
        cv2.line(marked, (0, y), (width - 1, y), (50, 56, 64), 1, cv2.LINE_AA)

    table_height, table_width = 252, 328
    composite = np.full((max(height, table_height), width + table_width, 3), (29, 34, 39), dtype=np.uint8)
    top = (composite.shape[0] - height) // 2
    composite[top:top + height, :width] = marked
    table_top = (composite.shape[0] - table_height) // 2
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(composite, "Kontribusi per area", (width + 20, table_top + 34), font, 0.62, neutral, 1, cv2.LINE_AA)
    for column, name in enumerate(("Kiri", "Tengah", "Kanan")):
        x = width + 79 + column * 77
        cv2.putText(composite, name, (x + 6, table_top + 67), font, 0.42, neutral, 1, cv2.LINE_AA)
    for row, name in enumerate(("Atas", "Tengah", "Bawah")):
        y = table_top + 79 + row * 46
        cv2.putText(composite, name, (width + 20, y + 24), font, 0.42, neutral, 1, cv2.LINE_AA)
        for column, score in enumerate(scores[row]):
            x = width + 79 + column * 77
            color = tuple(int(channel) for channel in colors[row, column])
            shade = tuple(round(48 + channel * strength[row, column] * 0.14) for channel in color)
            cv2.rectangle(composite, (x, y), (x + 69, y + 37), shade, -1)
            value = f"{score:+.3f}" if abs(score) >= 0.0005 else "0.000"
            cv2.putText(composite, value, (x + 6, y + 24), font, 0.46, color, 1, cv2.LINE_AA)

    total = scores.sum() + bias
    lines = [
        ("Hijau / negatif mendukung betina", female),
        ("Jingga / positif mendukung jantan", male),
        (f"Total area {scores.sum():+.3f}  |  Skor dasar {bias:+.3f}  |  Skor akhir {total:+.3f}", neutral),
        ("Skor area dihitung dari ikan hasil segmentasi dan tepi siluetnya.", neutral),
    ]
    return add_panel(composite, f"Prediksi {label.upper()}", lines, center_photo=True)


def measure(points, shape=None):
    expected = {name for name, _ in LANDMARKS}
    if not isinstance(points, dict) or points.keys() != expected:
        raise ValueError("Titik harus berisi kesembilan nama anatomi yang sesuai dokumentasi.")
    for name, point in points.items():
        if (
            not isinstance(point, (list, tuple))
            or len(point) != 2
            or any(type(value) is not int or value < 0 for value in point)
        ):
            raise ValueError(f"Titik {name} harus berupa dua bilangan bulat nonnegatif.")
        if shape is not None and (point[0] >= shape[1] or point[1] >= shape[0]):
            raise ValueError(f"Titik {name} berada di luar foto.")
    body_length = math.dist(points["moncong"], points["pangkal_ekor"])
    if body_length == 0:
        raise ValueError("Titik moncong dan pangkal ekor harus berbeda.")
    ratios = {}
    for name, label, start, end, _ in MEASUREMENTS:
        length = math.dist(points[start], points[end])
        if length == 0:
            raise ValueError(f"Kedua titik pengukuran {label.lower()} harus berbeda.")
        ratios[name] = length / body_length
    return ratios


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_rows(csv_path, *, automatic=False, extra_fields=()):
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        required = (*PHOTO_FIELDS, *extra_fields) if automatic else CSV_FIELDS
        if automatic and (not set(required).issubset(fields) or len(fields) != len(set(fields))):
            raise ValueError(f"CSV perlu kolom {', '.join(required)} dengan nama unik: {csv_path}")
        if not automatic and (len(fields) != len(required) or set(fields) != set(required)):
            raise ValueError(f"Kolom CSV tidak sesuai. Gunakan hasil perintah annotate: {csv_path}")
        rows = []
        for line, row in enumerate(reader, start=2):
            if None in row or any(row[field] is None for field in required):
                raise ValueError(f"Format CSV tidak valid pada baris {line}.")
            rows.append({field: row[field] for field in required})
    return rows


def load_dataset(csv_path, *, automatic=False, rows=None):
    if rows is None:
        rows = read_rows(csv_path, automatic=automatic)
    fish = {}
    images = set()
    features = []
    for line, row in enumerate(rows, start=2):
        filename, fish_id, label, variety = (
            row[field].strip() for field in PHOTO_FIELDS
        )
        if not filename or not fish_id or not variety or label not in LABELS:
            raise ValueError(f"Nama foto, ID, label, atau varietas tidak valid pada baris {line}.")
        image_path = (csv_path.parent / filename).resolve()
        if image_path in images:
            raise ValueError(f"Foto tercatat lebih dari sekali pada baris {line}: {filename}")
        images.add(image_path)
        if fish.setdefault(fish_id, (label, variety)) != (label, variety):
            raise ValueError(f"Label atau varietas untuk ID {fish_id} tidak konsisten.")
        if automatic:
            try:
                cutout, _ = isolate_fish(read_image(image_path))
            except ValueError as error:
                raise ValueError(f"{filename}: {error}") from error
            features.append(image_features(cutout))
        else:
            try:
                ratios = measure(json.loads(row["landmarks"]))
            except ValueError as error:
                raise ValueError(f"Anotasi tidak valid pada baris {line}: {error}") from error
            features.append([ratios[name] for name in FEATURES])
        row.update(filename=filename, fish_id=fish_id, label=label, varietas=variety)
    return rows, fish, np.asarray(features, dtype=float)


def new_tree():
    return DecisionTreeClassifier(max_depth=3, random_state=SEED)


def new_svm():
    return LinearSVC(random_state=SEED)


def evaluate(predictions, labels):
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=LABELS, average="macro", zero_division=0)),
        "matrix_labels": list(LABELS),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=LABELS).tolist(),
    }


def read_final_split(csv_path):
    splits = {"latih": [], "uji": []}
    fish = {}
    images = {}
    for line, row in enumerate(read_rows(csv_path, automatic=True, extra_fields=("split",)), start=2):
        row = {field: value.strip() for field, value in row.items()}
        filename, fish_id, label, variety, split = (
            row[field] for field in (*PHOTO_FIELDS, "split")
        )
        if not filename or not fish_id or not variety or label not in LABELS or split not in splits:
            raise ValueError(f"Foto, ID, label, varietas, atau split tidak valid pada baris {line}.")
        # Satu ID hanya boleh ada di satu kelompok agar foto ikan yang sama tidak bocor ke uji.
        assignment = (label, variety, split)
        if fish.setdefault(fish_id, assignment) != assignment:
            raise ValueError(f"ID {fish_id} memiliki label, varietas, atau split yang bertentangan.")
        path = csv_path.parent / filename
        checksum = sha256(path.read_bytes()).digest()
        if checksum in images:
            raise ValueError(f"Foto identik tercatat dua kali: {images[checksum]} dan {filename}.")
        images[checksum] = filename
        splits[split].append(row)
    for split, rows in splits.items():
        if {row["label"] for row in rows} != set(LABELS):
            raise ValueError(f"Set {split} harus memiliki foto jantan dan betina.")
    return splits["latih"], splits["uji"]


def train(csv_path, model_path, report_path, requested_folds, *, automatic=False, rows=None):
    if requested_folds < 2:
        raise ValueError("Jumlah fold minimal 2.")
    if len({csv_path.resolve(), model_path.resolve(), report_path.resolve()}) != 3:
        raise ValueError("Gunakan tiga lokasi berbeda untuk CSV, model, dan laporan.")
    rows, fish, features = load_dataset(csv_path, automatic=automatic, rows=rows)
    image_paths = {(csv_path.parent / row["filename"]).resolve() for row in rows}
    if image_paths.intersection((model_path.resolve(), report_path.resolve())):
        raise ValueError("Lokasi model dan laporan harus berbeda dari foto masukan.")
    fish_ids = sorted(fish)
    fish_labels = [fish[fish_id][0] for fish_id in fish_ids]
    fish_counts = Counter(fish_labels)
    folds = min(requested_folds, *(fish_counts[label] for label in LABELS))
    if folds < 2:
        raise ValueError("Butuh setidaknya dua ekor berbeda untuk setiap label agar model bisa dievaluasi.")

    groups = np.asarray([row["fish_id"] for row in rows])
    labels = np.asarray([row["label"] for row in rows])
    # Bagi bobot latih per ID ikan supaya banyak foto dari satu individu tidak mendominasi.
    photo_counts = Counter(groups)
    weights = np.asarray([1 / photo_counts[fish_id] for fish_id in groups])
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    if automatic:
        # Langkah 4. SVM linear belajar memisahkan jantan dan betina dari vektor fitur HOG.
        models = {"hog": (features, new_svm)}
        model_key, model_features, estimator_key = "hog", HOG_FEATURES, "svm"
    else:
        models = {"baseline_tail": (features[:, :1], new_tree), "combined": (features, new_tree)}
        model_key, model_features, estimator_key = "combined", FEATURES, "tree"
    predictions = {name: np.empty_like(labels) for name in models}
    fold_for_row = np.zeros(len(rows), dtype=int)

    # Bagi ID ikan ke dalam fold supaya seluruh foto satu individu ikut di kelompok yang sama.
    for fold, (train_indexes, test_indexes) in enumerate(splitter.split(fish_ids, fish_labels), start=1):
        in_train = np.isin(groups, [fish_ids[index] for index in train_indexes])
        in_test = np.isin(groups, [fish_ids[index] for index in test_indexes])
        for name, (inputs, create_model) in models.items():
            model = create_model().fit(inputs[in_train], labels[in_train], sample_weight=weights[in_train])
            predictions[name][in_test] = model.predict(inputs[in_test])
        fold_for_row[in_test] = fold

    report = {
        "folds": folds,
        "n_photos": len(rows),
        "n_fish": len(fish),
        "fish_per_label": {label: fish_counts[label] for label in LABELS},
        "photos_per_label": dict(Counter(labels)),
        "varieties": sorted({row["varietas"] for row in rows}),
        **{name: evaluate(result, labels) for name, result in predictions.items()},
        "predictions": [
            {
                "filename": row["filename"],
                "fish_id": row["fish_id"],
                "label": row["label"],
                "fold": int(fold_for_row[index]),
                **{name: str(result[index]) for name, result in predictions.items()},
            }
            for index, row in enumerate(rows)
        ],
    }
    # Setelah validasi silang, latih model yang disimpan dengan seluruh data latih.
    inputs, create_model = models[model_key]
    final_model = create_model().fit(inputs, labels, sample_weight=weights)
    with atomic_output(report_path) as temporary_report, atomic_output(model_path) as temporary_model:
        temporary_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        joblib.dump(
            {
                "version": MODEL_VERSION,
                "sklearn_version": sklearn.__version__,
                "features": model_features,
                estimator_key: final_model,
            },
            temporary_model,
            compress=3,
        )
    return report


def train_final(csv_path, output_dir, folds):
    model_path = output_dir / "model.joblib"
    report_path = output_dir / "evaluasi.json"
    training, test = read_final_split(csv_path)
    inputs = {csv_path.resolve()}
    inputs.update((csv_path.parent / row["filename"]).resolve() for row in training + test)
    if inputs.intersection((model_path.resolve(), report_path.resolve())):
        raise ValueError("Lokasi keluaran harus berbeda dari CSV dan foto masukan.")
    output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(output_dir / ".pelatihan.lock", timeout=5), TemporaryDirectory(dir=output_dir) as scratch:
        temporary_model = Path(scratch) / "model.joblib"
        validation = train(csv_path, temporary_model, Path(scratch) / "validasi.json", folds,
                           automatic=True, rows=training)
        report = {
            "dataset": os.path.relpath(csv_path.resolve(), output_dir.resolve()),
            "metode": "GrabCut + HOG + SVM linear",
            "validasi_silang": validation,
            # Langkah 5. Foto uji terpisah baru dipakai setelah model selesai dilatih.
            "uji_terpisah": compare_models({"model": temporary_model}, test, csv_path.parent),
        }
        with atomic_output(report_path) as temporary_report, atomic_output(model_path) as staged_model:
            temporary_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
            copyfile(temporary_model, staged_model)
    return report


def load_model(model_path, expected_features, command):
    saved = joblib.load(model_path)
    if not isinstance(saved, dict) or saved.get("version") != MODEL_VERSION or saved.get("features") != expected_features:
        raise ValueError(f"Format model tidak cocok. Latih ulang dengan perintah {command}.")
    if saved.get("sklearn_version") != sklearn.__version__:
        raise ValueError(f"Versi scikit-learn untuk model ini berbeda. Latih ulang dengan perintah {command}.")
    return saved


def predict_image(model_path, image, *, train_command="train-auto"):
    saved = load_model(model_path, HOG_FEATURES, train_command)
    svm = saved["svm"]
    # Langkah 6. Prediksi memakai GrabCut dan HOG yang sama dengan saat model dilatih.
    cutout, mask = isolate_fish(image)
    original, mirrored, photo_area = hog_views(cutout)
    features = [(original + mirrored) / 2]
    label = str(svm.predict(features)[0])
    # Skor SVM positif mendukung classes_[1]. Seragamkan skor visual agar positif berarti jantan.
    direction = 1 if svm.classes_[1] == "jantan" else -1
    scores = hog_region_scores(original, mirrored, direction * svm.coef_[0], photo_area)
    return label, scores, direction * float(svm.intercept_[0]), cutout, mask


def compare_models(models, test_rows, folder):
    predictions = []
    for row in test_rows:
        image = read_image(folder / row["filename"])
        result = {key: row[key] for key in ("fish_id", "filename", "label")}
        for name, model in models.items():
            try:
                result[name] = predict_image(model, image)[0]
            except (ValueError, cv2.error) as error:
                result[name] = "gagal_segmentasi"
                result[f"{name}_error"] = str(error)
        predictions.append(result)

    labels = [row["label"] for row in predictions]
    comparison = {"jumlah_foto_uji": len(labels), "prediksi": predictions}
    for name in models:
        guesses = [row[name] for row in predictions]
        comparison[name] = {
            **evaluate(guesses, labels),
            "gagal_segmentasi_per_label": {
                label: sum(actual == label and guess == "gagal_segmentasi"
                           for actual, guess in zip(labels, guesses, strict=True))
                for label in LABELS
            },
        }
    return comparison


def prevent_overwrite(output, *inputs):
    if any(path and output.resolve() == path.resolve() for path in inputs):
        raise ValueError(f"Lokasi keluaran sama dengan salah satu file masukan: {output}")


def train_final_command(args):
    report = train_final(args.csv, args.output_dir, args.folds)
    validation = report["validasi_silang"]
    holdout = report["uji_terpisah"]
    predictions = holdout["prediksi"]
    metrics = holdout["model"]
    correct = sum(row["label"] == row["model"] for row in predictions)
    print(f"Latih {validation['n_photos']} foto. Validasi {validation['folds']} fold "
          f"{validation['hog']['accuracy']:.1%}.")
    print(f"Uji terpisah {correct}/{len(predictions)} benar ({metrics['accuracy']:.1%}). "
          f"F1 makro {metrics['macro_f1']:.3f}.")
    print(f"Model dan laporan tersimpan di {args.output_dir}")
    return True


def predict_auto_command(args):
    prevent_overwrite(args.output, args.image, args.model)
    mask_output = args.output.with_name(f"{args.output.stem}-mask.png")
    prevent_overwrite(mask_output, args.image, args.model, args.output)
    if not args.model.is_file():
        raise ValueError(f"Model belum tersedia di {args.model}. Jalankan {args.train_name} lebih dulu.")
    image = read_image(args.image)
    label, scores, bias, cutout, mask = predict_image(args.model, image, train_command=args.train_name)
    # Kisi 3 × 3 menampilkan kontribusi fitur HOG, dan mask menunjukkan piksel yang dipakai.
    write_image(args.output, automatic_prediction_overlay(cutout, mask, label, scores, bias))
    write_image(mask_output, mask)
    print(f"Prediksi {label}")
    print(f"Gambar prediksi tersimpan di {args.output}")
    print(f"Mask segmentasi tersimpan di {mask_output}")
    return True


def web_image(image):
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise OSError("Gambar hasil prediksi gagal dibuat.")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def make_web_handler(model_path, *, pages=None, max_upload_mb=10, prediction_paths=("/prediksi",)):
    class CupangHandler(BaseHTTPRequestHandler):
        timeout = 15

        def reply(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def json_reply(self, status, **data):
            self.reply(status, "application/json; charset=utf-8", json.dumps(data).encode("utf-8"))

        def do_GET(self):
            page = pages.get(self.path) if pages else None
            if page is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.reply(HTTPStatus.OK, *page)

        def do_POST(self):
            if self.path not in prediction_paths:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            if self.headers.get_content_type() != "application/octet-stream":
                self.json_reply(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, error="Kirim satu file foto.")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if size <= 0:
                self.json_reply(HTTPStatus.BAD_REQUEST, error="Pilih foto terlebih dahulu.")
                return
            if size > max_upload_mb * 1024 ** 2:
                self.json_reply(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, error=f"Ukuran foto maksimal {max_upload_mb} MB.")
                return
            data = self.rfile.read(size)
            supported = data.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")) or (
                data.startswith(b"RIFF") and data[8:12] == b"WEBP"
            )
            if len(data) != size or not supported:
                self.json_reply(HTTPStatus.BAD_REQUEST, error="Gunakan foto JPG, PNG, atau WebP yang bisa dibuka.")
                return
            try:
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            except cv2.error:
                image = None
            if image is None:
                self.json_reply(HTTPStatus.BAD_REQUEST, error="Foto gagal dibaca. Coba file lain.")
                return

            try:
                label, scores, bias, cutout, mask = predict_image(model_path, image, train_command="train")
                overlay = web_image(automatic_prediction_overlay(cutout, mask, label, scores, bias))
                mask_image = web_image(mask)
                segmented = cv2.cvtColor(cutout, cv2.COLOR_BGR2BGRA)
                segmented[:, :, 3] = mask
                segmented_image = web_image(segmented)
            except ValueError as error:
                self.json_reply(HTTPStatus.UNPROCESSABLE_ENTITY, error=str(error))
                return
            except cv2.error:
                self.json_reply(HTTPStatus.UNPROCESSABLE_ENTITY, error="Foto gagal diproses. Coba foto lain.")
                return
            except OSError as error:
                self.log_error("%s", error)
                self.json_reply(HTTPStatus.INTERNAL_SERVER_ERROR, error="Server gagal membuat hasil prediksi.")
                return
            area_total = float(scores.sum())
            self.json_reply(
                HTTPStatus.OK, label=label, overlay=overlay, mask=mask_image,
                segmented=segmented_image, scores=scores.tolist(),
                score_summary={"area_total": area_total, "bias": bias, "decision": area_total + bias},
            )

    return CupangHandler


def web_command(args):
    if not 0 <= args.port <= 65535:
        raise ValueError("Port harus antara 0 dan 65535.")
    if not args.model.is_file():
        raise ValueError(f"Model belum tersedia di {args.model}. Jalankan train lebih dulu.")
    load_model(args.model, HOG_FEATURES, "train")

    pages = {
        "/": ("text/html; charset=utf-8", (PROJECT_DIR / "web.html").read_bytes()),
        "/contoh.jpg": ("image/jpeg", (PROJECT_DIR / "data/foto/jantan/j010.jpg").read_bytes()),
        "/contoh-mask.png": ("image/png", (PROJECT_DIR / "assets" / "contoh-mask.png").read_bytes()),
    }
    handler = make_web_handler(args.model, pages=pages)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Buka http://127.0.0.1:{server.server_port} di browser.", flush=True)
        server.serve_forever()


def build_parser():
    parser = argparse.ArgumentParser(description="Klasifikasi jenis kelamin ikan cupang dari satu foto.")
    commands = parser.add_subparsers(dest="command", required=True)

    fit = commands.add_parser("train", help="Latih model dan uji pada foto terpisah.")
    fit.add_argument("--csv", type=Path, default=PROJECT_DIR / "data" / "labels-final.csv")
    fit.add_argument("--output-dir", type=Path, default=FINAL_OUTPUT)
    fit.add_argument("--folds", type=int, default=5, help="Jumlah fold maksimum untuk validasi.")
    fit.set_defaults(handler=train_final_command)

    predict = commands.add_parser("predict", help="Prediksi jantan atau betina.")
    predict.add_argument("image", type=Path)
    predict.add_argument("--model", type=Path, default=FINAL_OUTPUT / "model.joblib")
    predict.add_argument("--output", type=Path, default=FINAL_OUTPUT / "prediksi.png")
    predict.set_defaults(handler=predict_auto_command, train_name="train")

    web = commands.add_parser("web", help="Buka aplikasi klasifikasi di browser.")
    web.add_argument("--port", type=int, default=8000)
    web.add_argument("--model", type=Path, default=FINAL_OUTPUT / "model.joblib")
    web.set_defaults(handler=web_command)
    return parser


def main():
    args = build_parser().parse_args()
    try:
        completed = args.handler(args)
    except (OSError, ValueError, cv2.error, Timeout) as error:
        print(f"Gagal: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        completed = False
    if not completed:
        print("Dibatalkan.")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
