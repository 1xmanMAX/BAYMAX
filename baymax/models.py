"""Descarga los modelos la primera vez y comprueba que no estén alterados."""

import hashlib
import urllib.request
from pathlib import Path

_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
MODELS = {
    # Personas. Licencia Apache 2.0.
    "yolox_tiny.onnx": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
        "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
    ),
    # Encontrar rostros. Licencia MIT.
    "yunet.onnx": (
        f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    # Comparar rostros. Licencia Apache 2.0.
    "sface.onnx": (
        f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}


def ensure_models(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, sha256) in MODELS.items():
        path = folder / name
        if path.exists() and _sha256(path) == sha256:
            continue
        print(f"Descargando {name} (solo la primera vez)...", flush=True)
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as response:
            partial.write_bytes(response.read())
        if _sha256(partial) != sha256:
            partial.unlink()
            raise RuntimeError(f"{name} no coincide con el modelo esperado.")
        partial.replace(path)
    return folder


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
