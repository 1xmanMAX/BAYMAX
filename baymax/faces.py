"""Reconoce a la gente de casa con YuNet + SFace. Nada sale de este ordenador.

Cada persona es una carpeta con sus fotos: datos/personas/Ana/1.jpg
"""

from pathlib import Path

import cv2
import numpy as np

from .detector import Person

MIN_FACE = 40  # píxeles de ancho; con menos, los parecidos no son fiables


class FaceRecognizer:
    def __init__(self, models: Path, people_dir: Path, similarity: float):
        self.finder = cv2.FaceDetectorYN.create(str(models / "yunet.onnx"), "", (320, 320), 0.8)
        self.encoder = cv2.FaceRecognizerSF.create(str(models / "sface.onnx"), "")
        self.similarity = similarity
        self.known: list[tuple[str, np.ndarray]] = []
        people_dir.mkdir(parents=True, exist_ok=True)
        for photo in sorted(people_dir.glob("*/*")):
            if photo.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            # imdecode y no imread: en Windows imread falla con tildes y eñes.
            image = cv2.imdecode(np.frombuffer(photo.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            feature = None if image is None else self._encode(image)
            if feature is None:
                print(f"OJO: no encuentro un rostro claro en {photo}", flush=True)
            else:
                self.known.append((photo.parent.name, feature))

    @property
    def names(self) -> list[str]:
        return sorted({name for name, _ in self.known})

    def identify(self, frame: np.ndarray, person: Person) -> str | None:
        """Nombre de la persona, o None si no se ve el rostro o no es conocido."""
        if not self.known:
            return None
        top, left = max(person.y, 0), max(person.x, 0)
        # De cuerpo entero basta la mitad de arriba. Muy cerca solo se ve el busto y la
        # cara puede llegar más abajo, así que se mira más.
        tall = min(person.h, max(person.h // 2, int(person.w * 1.3)))
        crop = frame[top : max(person.y + tall, 0), left : max(person.x + person.w, 0)]
        if crop.shape[0] < MIN_FACE or crop.shape[1] < MIN_FACE:
            return None
        feature = self._encode(np.ascontiguousarray(crop))
        if feature is None:
            return None
        score, name = max(
            (self.encoder.match(feature, known, cv2.FaceRecognizerSF_FR_COSINE), name)
            for name, known in self.known
        )
        return name if score >= self.similarity else None

    def _encode(self, image: np.ndarray) -> np.ndarray | None:
        # Las fotos de móvil son enormes y el buscador falla con caras gigantes.
        scale = min(1, 1000 / max(image.shape[:2]))
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        self.finder.setInputSize((image.shape[1], image.shape[0]))
        _, faces = self.finder.detect(image)
        if faces is None:
            return None
        face = max(faces, key=lambda f: f[2] * f[3])
        if face[2] < MIN_FACE:
            return None
        return self.encoder.feature(self.encoder.alignCrop(image, face)).copy()
