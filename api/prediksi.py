from os import environ
from pathlib import Path

environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "24000000")

from klasifikasi_cupang import make_web_handler

PredictionHandler = make_web_handler(
    Path(__file__).resolve().parents[1] / "model.joblib",
    max_upload_mb=4,
    prediction_paths=("/prediksi", "/api/prediksi"),
)


class handler(PredictionHandler):
    pass
