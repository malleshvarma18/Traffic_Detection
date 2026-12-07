import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class CameraGeometry:
    """Projects 2D image pixels onto the 3D ground plane (Z = 0) using calibrated camera parameters."""

    rvec: np.ndarray
    tvec: np.ndarray
    focal_length: float
    calib_width: int = 320
    calib_height: int = 240

    def __post_init__(self) -> None:
        self.rvec = np.asarray(self.rvec, dtype=np.float64).reshape(3, 1)
        self.tvec = np.asarray(self.tvec, dtype=np.float64).reshape(3, 1)
        self.focal_length = float(self.focal_length)
        self.rmat, _ = cv2.Rodrigues(self.rvec)

    @classmethod
    def from_pf_results(
        cls,
        pf_json_path: str,
        calib_width: int = 320,
        calib_height: int = 240,
    ) -> "CameraGeometry":
        """Load calibrated camera extrinsics and focal length from a pf_results.json file."""
        with open(pf_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            rvec=data["rvec"],
            tvec=data["tvec"],
            focal_length=data["f"],
            calib_width=calib_width,
            calib_height=calib_height,
        )

    def pixel_to_ground(
        self,
        px: float,
        py: float,
        src_width: Optional[int] = None,
        src_height: Optional[int] = None,
        z: float = 0.0,
    ) -> Optional[Tuple[float, float]]:
        """Back-project an image pixel (px, py) onto the horizontal plane Z = z in world meters.

        Scales coordinates from (src_width, src_height) to (calib_width, calib_height) when provided.
        Returns None if the camera ray is parallel to the ground plane.
        """
        if src_width and src_height:
            px = px * (self.calib_width / float(src_width))
            py = py * (self.calib_height / float(src_height))

        u = (px - (self.calib_width // 2)) / self.focal_length
        v = (py - (self.calib_height // 2)) / self.focal_length

        rmat = self.rmat
        tvec = self.tvec
        a_mat = np.array(
            [
                [rmat[0, 0] - u * rmat[2, 0], rmat[0, 1] - u * rmat[2, 1]],
                [rmat[1, 0] - v * rmat[2, 0], rmat[1, 1] - v * rmat[2, 1]],
            ],
            dtype=np.float64,
        )
        b_vec = np.array(
            [
                [-(tvec[0, 0] - u * tvec[2, 0]) - (rmat[0, 2] - u * rmat[2, 2]) * z],
                [-(tvec[1, 0] - v * tvec[2, 0]) - (rmat[1, 2] - v * rmat[2, 2]) * z],
            ],
            dtype=np.float64,
        )

        if abs(np.linalg.det(a_mat)) < 1e-9:
            return None

        world_xy = np.linalg.solve(a_mat, b_vec)
        return float(world_xy[0, 0]), float(world_xy[1, 0])

    def ground_distance_meters(
        self,
        pt1: Sequence[float],
        pt2: Sequence[float],
        src_width: Optional[int] = None,
        src_height: Optional[int] = None,
        z: float = 0.0,
    ) -> Optional[float]:
        """Compute Euclidean ground-plane distance (meters) between two image points."""
        g1 = self.pixel_to_ground(pt1[0], pt1[1], src_width, src_height, z=z)
        g2 = self.pixel_to_ground(pt2[0], pt2[1], src_width, src_height, z=z)
        if g1 is None or g2 is None:
            return None
        return float(np.hypot(g2[0] - g1[0], g2[1] - g1[1]))

    def polyline_length_meters(
        self,
        points: Sequence[Sequence[float]],
        src_width: Optional[int] = None,
        src_height: Optional[int] = None,
        z: float = 0.0,
    ) -> float:
        """Compute total ground-plane length (meters) along a sequence of image points."""
        if len(points) < 2:
            raise ValueError("At least 2 points are required to measure road length.")

        total_m = 0.0
        for i in range(len(points) - 1):
            seg = self.ground_distance_meters(points[i], points[i + 1], src_width, src_height, z=z)
            if seg is None:
                raise ValueError(f"Segment {i} -> {i + 1} projects parallel to the ground plane.")
            total_m += seg
        return total_m


def _scale_points(
    points: np.ndarray,
    ref_width: Optional[int],
    ref_height: Optional[int],
    target_width: int,
    target_height: int,
) -> np.ndarray:
    pts = points.astype(np.float64, copy=True)
    if ref_width and ref_height:
        pts[:, 0] *= target_width / float(ref_width)
        pts[:, 1] *= target_height / float(ref_height)
    return pts


def _auto_centerline_from_polygon(poly: np.ndarray) -> np.ndarray:
    """Estimate a top-to-bottom centerline polyline from a road/lane polygon."""
    y_min, y_max = float(np.min(poly[:, 1])), float(np.max(poly[:, 1]))
    span = max(y_max - y_min, 1.0)
    top_pts = poly[poly[:, 1] <= y_min + 0.15 * span]
    bot_pts = poly[poly[:, 1] >= y_max - 0.15 * span]
    p_top = [float(np.mean(top_pts[:, 0])), float(np.mean(top_pts[:, 1]))]
    p_bot = [float(np.mean(bot_pts[:, 0])), float(np.mean(bot_pts[:, 1]))]
    return np.array([p_top, p_bot], dtype=np.float64)


@dataclass
class LaneROI:
    """Single lane polygon and optional reference length polyline."""

    name: str
    polygon: np.ndarray
    length_line: Optional[np.ndarray] = None
    ref_width: Optional[int] = None
    ref_height: Optional[int] = None

    def scaled_polygon(self, target_width: int, target_height: int) -> np.ndarray:
        pts = _scale_points(self.polygon, self.ref_width, self.ref_height, target_width, target_height)
        return np.round(pts).astype(np.int32)

    def scaled_length_line(self, target_width: int, target_height: int) -> np.ndarray:
        if self.length_line is not None:
            return _scale_points(
                self.length_line, self.ref_width, self.ref_height, target_width, target_height
            )
        return _auto_centerline_from_polygon(
            self.scaled_polygon(target_width, target_height).astype(np.float64)
        )

    def contains_point(self, x: float, y: float, target_width: int, target_height: int) -> bool:
        poly = self.scaled_polygon(target_width, target_height)
        return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0

    def measure_length_meters(
        self, geometry: CameraGeometry, target_width: int, target_height: int
    ) -> float:
        line = self.scaled_length_line(target_width, target_height)
        return geometry.polyline_length_meters(line, target_width, target_height)


@dataclass
class RoadROI:
    """Road ROI supporting both overall road_area and individual lane_* polygons."""

    polygon: Optional[np.ndarray] = None
    length_line: Optional[np.ndarray] = None
    lanes: List[LaneROI] = field(default_factory=list)
    ref_width: Optional[int] = None
    ref_height: Optional[int] = None
    num_lanes: int = 1

    @classmethod
    def from_labelme_json(cls, json_path: str, num_lanes: Optional[int] = None) -> "RoadROI":
        """Load road_area, optional real_length, and optional lane_* polygons from labelme JSON."""
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ref_w = data.get("imageWidth")
        ref_h = data.get("imageHeight")
        road_poly = None
        road_length = None
        lane_polys: Dict[str, np.ndarray] = {}
        lane_lengths: Dict[str, np.ndarray] = {}

        for shape in data.get("shapes", []):
            raw_label = str(shape.get("label", "")).strip()
            label = raw_label.lower()
            pts = np.asarray(shape.get("points", []), dtype=np.float64)

            if label == "road_area" and len(pts) >= 3:
                road_poly = pts
            elif label in {"real_length", "real"} and len(pts) >= 2:
                road_length = pts
            elif label.startswith("lane_") and label.endswith("_length") and len(pts) >= 2:
                lane_key = raw_label[: -len("_length")]
                lane_lengths[lane_key.lower()] = pts
            elif label.startswith("lane_") and len(pts) >= 3:
                lane_polys[raw_label] = pts
            elif "length" in label and not label.startswith("lane_") and len(pts) >= 2:
                road_length = pts

        lanes: List[LaneROI] = []
        for lane_name in sorted(lane_polys.keys()):
            lanes.append(
                LaneROI(
                    name=lane_name,
                    polygon=lane_polys[lane_name],
                    length_line=lane_lengths.get(lane_name.lower()),
                    ref_width=ref_w,
                    ref_height=ref_h,
                )
            )

        if road_poly is None and not lanes:
            raise ValueError(
                f"No 'road_area' or 'lane_*' polygons with >=3 points found in {json_path}"
            )

        effective_lanes = num_lanes if num_lanes is not None else (len(lanes) if lanes else 1)
        return cls(
            polygon=road_poly,
            length_line=road_length,
            lanes=lanes,
            ref_width=ref_w,
            ref_height=ref_h,
            num_lanes=max(1, int(effective_lanes)),
        )

    def scaled_polygon(self, target_width: int, target_height: int) -> Optional[np.ndarray]:
        """Return overall road_area polygon scaled to (target_width, target_height)."""
        if self.polygon is None:
            return None
        pts = _scale_points(
            self.polygon, self.ref_width, self.ref_height, target_width, target_height
        )
        return np.round(pts).astype(np.int32)

    def scaled_length_line(self, target_width: int, target_height: int) -> np.ndarray:
        """Return reference road length polyline scaled to (target_width, target_height)."""
        if self.length_line is not None:
            return _scale_points(
                self.length_line, self.ref_width, self.ref_height, target_width, target_height
            )
        poly = self.scaled_polygon(target_width, target_height)
        if poly is not None:
            return _auto_centerline_from_polygon(poly.astype(np.float64))
        if self.lanes:
            return self.lanes[0].scaled_length_line(target_width, target_height)
        raise ValueError("Cannot determine road length polyline without road_area or lanes.")

    def assign_lane(self, x: float, y: float, target_width: int, target_height: int) -> Optional[str]:
        """Return the lane name containing (x, y), 'road_area' if inside overall ROI only, or None."""
        for lane in self.lanes:
            if lane.contains_point(x, y, target_width, target_height):
                return lane.name
        poly = self.scaled_polygon(target_width, target_height)
        if poly is not None and cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
            return "road_area"
        return None

    def contains_point(self, x: float, y: float, target_width: int, target_height: int) -> bool:
        """Return True if pixel (x, y) lies inside any lane polygon or the overall road_area."""
        return self.assign_lane(x, y, target_width, target_height) is not None

    def measure_lane_lengths_meters(
        self, geometry: CameraGeometry, target_width: int, target_height: int
    ) -> Dict[str, float]:
        """Measure calibrated ground-plane length (meters) for each defined lane."""
        return {
            lane.name: lane.measure_length_meters(geometry, target_width, target_height)
            for lane in self.lanes
        }

    def measure_length_meters(
        self, geometry: CameraGeometry, target_width: int, target_height: int
    ) -> float:
        """Measure overall monitored road segment length (meters)."""
        if self.length_line is not None or self.polygon is not None:
            line = self.scaled_length_line(target_width, target_height)
            return geometry.polyline_length_meters(line, target_width, target_height)
        lane_lengths = self.measure_lane_lengths_meters(geometry, target_width, target_height)
        return float(np.mean(list(lane_lengths.values())))
