import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

COCO_VEHICLE_NAMES = {"car", "motorcycle", "bus", "truck"}


@dataclass
class Detection:
    """Single vehicle bounding box detection in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str
    track_id: Optional[int] = None

    @property
    def ground_point(self) -> Tuple[float, float]:
        """Bottom-center pixel coordinate approximating road contact."""
        return (0.5 * (self.x1 + self.x2), float(self.y2))

    @property
    def center_point(self) -> Tuple[float, float]:
        """2D bounding-box center coordinate (used by base paper)."""
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    def anchor_point(self, mode: str = "ground") -> Tuple[float, float]:
        """Return either 'ground' (bottom-center) or 'center' (box center) anchor point."""
        if mode == "center":
            return self.center_point
        if mode == "ground":
            return self.ground_point
        raise ValueError(f"Unsupported anchor mode: {mode}")


def _resolve_vehicle_classes(
    names: Dict[int, str], requested_classes: Optional[Sequence[int]]
) -> Optional[List[int]]:
    if requested_classes is not None:
        return [int(c) for c in requested_classes]
    vehicle_ids = [
        int(k) for k, v in names.items() if str(v).strip().lower() in COCO_VEHICLE_NAMES
    ]
    return vehicle_ids if vehicle_ids else None


class BaseDetector:
    """Interface for vehicle detection backends."""

    def detect(
        self, frame: np.ndarray, image_name: Optional[str] = None
    ) -> List[Detection]:
        raise NotImplementedError


class YoloLabelFileDetector(BaseDetector):
    """Loads pre-computed YOLO-format .txt detections matching image filenames."""

    def __init__(
        self,
        labels_dir: str,
        classes: Optional[Sequence[int]] = None,
        class_names: Optional[Dict[int, str]] = None,
    ) -> None:
        self.labels_dir = Path(labels_dir)
        if not self.labels_dir.is_dir():
            raise FileNotFoundError(f"Labels directory not found: {self.labels_dir}")
        self.classes = set(int(c) for c in classes) if classes is not None else None
        self.class_names = class_names or {0: "vehicle"}

    def detect(
        self, frame: np.ndarray, image_name: Optional[str] = None
    ) -> List[Detection]:
        if not image_name:
            return []
        label_path = self.labels_dir / f"{Path(image_name).stem}.txt"
        if not label_path.is_file():
            return []

        h, w = frame.shape[:2]
        detections: List[Detection] = []
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                if self.classes is not None and cls_id not in self.classes:
                    continue
                xc, yc, bw, bh = map(float, parts[1:5])
                conf = float(parts[5]) if len(parts) >= 6 else 1.0
                x1 = (xc - 0.5 * bw) * w
                y1 = (yc - 0.5 * bh) * h
                x2 = (xc + 0.5 * bw) * w
                y2 = (yc + 0.5 * bh) * h
                detections.append(
                    Detection(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        confidence=conf,
                        class_id=cls_id,
                        class_name=self.class_names.get(cls_id, f"class_{cls_id}"),
                    )
                )
        return detections


class UltralyticsDetector(BaseDetector):
    """Runs detection or ByteTrack/BoT-SORT tracking via the ultralytics package."""

    def __init__(
        self,
        weights: str = "yolo11n.pt",
        conf: float = 0.25,
        imgsz: int = 640,
        classes: Optional[Sequence[int]] = None,
        track: bool = False,
        tracker: str = "bytetrack.yaml",
        device: str = "",
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.track = track
        self.tracker = tracker
        self.device = device or None
        self.names = {int(k): str(v) for k, v in self.model.names.items()}
        self.classes = _resolve_vehicle_classes(self.names, classes)

    def detect(
        self, frame: np.ndarray, image_name: Optional[str] = None
    ) -> List[Detection]:
        kwargs = {
            "source": frame,
            "conf": self.conf,
            "imgsz": self.imgsz,
            "classes": self.classes,
            "verbose": False,
        }
        if self.device:
            kwargs["device"] = self.device
        if self.track:
            results = self.model.track(persist=True, tracker=self.tracker, **kwargs)
        else:
            results = self.model.predict(**kwargs)

        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        track_ids = (
            boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)
        )

        detections: List[Detection] = []
        for (x1, y1, x2, y2), conf, cls_id, tid in zip(xyxy, confs, cls_ids, track_ids):
            detections.append(
                Detection(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=self.names.get(int(cls_id), str(cls_id)),
                    track_id=int(tid) if tid is not None else None,
                )
            )
        return detections


class Yolov5LocalDetector(BaseDetector):
    """Loads a local ultralytics/yolov5 checkout with standard or custom .pt weights."""

    def __init__(
        self,
        yolov5_dir: str,
        weights: str,
        conf: float = 0.25,
        imgsz: int = 640,
        classes: Optional[Sequence[int]] = None,
    ) -> None:
        import torch

        if not os.path.isdir(yolov5_dir):
            raise FileNotFoundError(f"YOLOv5 directory not found: {yolov5_dir}")
        if not os.path.isfile(weights):
            raise FileNotFoundError(f"YOLOv5 weights not found: {weights}")

        self.model = torch.hub.load(
            yolov5_dir, "custom", path=weights, source="local", verbose=False
        )
        self.model.conf = conf
        self.imgsz = imgsz
        self.names = {int(k): str(v) for k, v in self.model.names.items()}
        resolved = _resolve_vehicle_classes(self.names, classes)
        if resolved is not None:
            self.model.classes = resolved

    def detect(
        self, frame: np.ndarray, image_name: Optional[str] = None
    ) -> List[Detection]:
        rgb = frame[:, :, ::-1]
        results = self.model(rgb, size=self.imgsz)
        rows = results.xyxy[0].cpu().numpy()
        detections: List[Detection] = []
        for x1, y1, x2, y2, conf, cls_id in rows:
            cid = int(cls_id)
            detections.append(
                Detection(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    confidence=float(conf),
                    class_id=cid,
                    class_name=self.names.get(cid, str(cid)),
                )
            )
        return detections
