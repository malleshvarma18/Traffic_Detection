from collections import Counter, deque
from dataclasses import asdict, dataclass
from typing import Deque, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from traffic_density.detector import Detection
from traffic_density.geometry import CameraGeometry, RoadROI

DEFAULT_PCE_WEIGHTS: Dict[str, float] = {
    "car": 1.0,
    "sedan": 1.0,
    "suv": 1.0,
    "taxi": 1.0,
    "van": 1.2,
    "pickup": 1.2,
    "motorcycle": 0.5,
    "motorbike": 0.5,
    "bicycle": 0.3,
    "bus": 2.5,
    "truck": 2.5,
    "vehicle": 1.0,
}

LANE_COLORS: List[Tuple[int, int, int]] = [
    (255, 190, 50),
    (80, 220, 120),
    (255, 130, 180),
    (70, 200, 255),
    (160, 140, 255),
    (120, 240, 220),
]


@dataclass
class LaneDensityMetrics:
    """Calibrated density and vehicle-type metrics for a single lane."""

    lane_name: str
    length_m: float
    vehicle_count: int
    pce_count: float
    density_veh_per_km: float
    density_pce_per_km: float
    class_counts: Dict[str, int]
    congestion_level: str
    center_vehicle_count: Optional[int] = None

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class FrameDensityResult:
    """Computed vehicle counts, PCE-weighted density, and per-lane metrics for one frame."""

    frame_index: int
    source_name: str
    anchor_mode: str
    total_detections: int
    roi_vehicle_count: int
    smoothed_count: float
    pce_count: float
    smoothed_pce_count: float
    unique_tracked_vehicles: int
    road_length_m: float
    num_lanes: int
    density_veh_per_km: float
    density_per_lane: float
    pce_density_per_km: float
    pce_density_per_lane: float
    congestion_level: str
    class_counts: Dict[str, int]
    lane_metrics: Dict[str, LaneDensityMetrics]
    center_roi_count: Optional[int] = None
    center_vs_ground_mismatches: int = 0

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["lane_metrics"] = {k: v.to_dict() for k, v in self.lane_metrics.items()}
        return data


def classify_congestion(density_per_lane: float) -> str:
    """Classify congestion level using per-lane effective density (PCE/km/lane)."""
    if density_per_lane < 11.0:
        return "Free Flow"
    if density_per_lane < 20.0:
        return "Moderate"
    if density_per_lane < 35.0:
        return "Heavy"
    return "Congested"


def get_pce_weight(class_name: str, pce_weights: Dict[str, float]) -> float:
    key = class_name.strip().lower()
    return float(pce_weights.get(key, pce_weights.get("vehicle", 1.0)))


class TrafficDensityEstimator:
    """Estimates per-lane and road-wide traffic density with PCE weighting and anchor comparison."""

    def __init__(
        self,
        geometry: CameraGeometry,
        roi: RoadROI,
        smooth_window: int = 1,
        anchor_mode: str = "ground",
        pce_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        if anchor_mode not in {"ground", "center", "compare"}:
            raise ValueError(f"Unsupported anchor_mode: {anchor_mode}")
        self.geometry = geometry
        self.roi = roi
        self.anchor_mode = anchor_mode
        self.pce_weights = dict(DEFAULT_PCE_WEIGHTS)
        if pce_weights:
            self.pce_weights.update({k.strip().lower(): float(v) for k, v in pce_weights.items()})

        self.count_history: Deque[int] = deque(maxlen=max(1, int(smooth_window)))
        self.pce_history: Deque[float] = deque(maxlen=max(1, int(smooth_window)))
        self.seen_track_ids: Set[int] = set()
        self._cached_dims: Optional[Tuple[int, int]] = None
        self._cached_road_length_m: Optional[float] = None
        self._cached_lane_lengths_m: Dict[str, float] = {}

    def _ensure_lengths(self, width: int, height: int) -> Tuple[float, Dict[str, float]]:
        if self._cached_dims != (width, height) or self._cached_road_length_m is None:
            self._cached_road_length_m = self.roi.measure_length_meters(
                self.geometry, width, height
            )
            self._cached_lane_lengths_m = self.roi.measure_lane_lengths_meters(
                self.geometry, width, height
            )
            self._cached_dims = (width, height)
        return self._cached_road_length_m, self._cached_lane_lengths_m

    def process_frame(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        frame_index: int,
        source_name: str,
        draw: bool = True,
    ) -> Tuple[FrameDensityResult, np.ndarray]:
        """Assign vehicles to lanes/ROI, compute raw & PCE densities, and optionally annotate."""
        height, width = frame.shape[:2]
        road_length_m, lane_lengths_m = self._ensure_lengths(width, height)
        road_length_km = max(road_length_m / 1000.0, 1e-6)

        primary_anchor = "center" if self.anchor_mode == "center" else "ground"
        compare_mode = self.anchor_mode == "compare"

        primary_lanes: List[Optional[str]] = []
        center_lanes: List[Optional[str]] = []
        shifted_flags: List[bool] = []

        roi_count = 0
        pce_total = 0.0
        class_counter: Counter = Counter()
        per_lane_counts: Dict[str, int] = {lane.name: 0 for lane in self.roi.lanes}
        per_lane_pce: Dict[str, float] = {lane.name: 0.0 for lane in self.roi.lanes}
        per_lane_classes: Dict[str, Counter] = {lane.name: Counter() for lane in self.roi.lanes}
        center_lane_counts: Dict[str, int] = {lane.name: 0 for lane in self.roi.lanes}

        center_roi_count = 0
        mismatches = 0

        for det in detections:
            px, py = det.anchor_point(primary_anchor)
            assigned = self.roi.assign_lane(px, py, width, height)
            primary_lanes.append(assigned)

            if assigned is not None:
                roi_count += 1
                w_pce = get_pce_weight(det.class_name, self.pce_weights)
                pce_total += w_pce
                cls_key = det.class_name.strip().lower()
                class_counter[cls_key] += 1
                if det.track_id is not None:
                    self.seen_track_ids.add(det.track_id)
                if assigned in per_lane_counts:
                    per_lane_counts[assigned] += 1
                    per_lane_pce[assigned] += w_pce
                    per_lane_classes[assigned][cls_key] += 1

            if compare_mode:
                cx, cy = det.center_point
                c_assigned = self.roi.assign_lane(cx, cy, width, height)
                center_lanes.append(c_assigned)
                if c_assigned is not None:
                    center_roi_count += 1
                    if c_assigned in center_lane_counts:
                        center_lane_counts[c_assigned] += 1
                shifted = (assigned != c_assigned) and (assigned is not None or c_assigned is not None)
                shifted_flags.append(shifted)
                if shifted:
                    mismatches += 1
            else:
                center_lanes.append(None)
                shifted_flags.append(False)

        self.count_history.append(roi_count)
        self.pce_history.append(pce_total)
        smoothed_count = float(np.mean(self.count_history))
        smoothed_pce = float(np.mean(self.pce_history))

        density_veh_per_km = smoothed_count / road_length_km
        density_per_lane = density_veh_per_km / float(self.roi.num_lanes)
        pce_density_per_km = smoothed_pce / road_length_km
        pce_density_per_lane = pce_density_per_km / float(self.roi.num_lanes)
        congestion = classify_congestion(pce_density_per_lane)

        lane_metrics: Dict[str, LaneDensityMetrics] = {}
        for lane in self.roi.lanes:
            lname = lane.name
            l_m = lane_lengths_m[lname]
            l_km = max(l_m / 1000.0, 1e-6)
            v_cnt = per_lane_counts[lname]
            l_pce = per_lane_pce[lname]
            d_veh = v_cnt / l_km
            d_pce = l_pce / l_km
            lane_metrics[lname] = LaneDensityMetrics(
                lane_name=lname,
                length_m=round(l_m, 2),
                vehicle_count=v_cnt,
                pce_count=round(l_pce, 2),
                density_veh_per_km=round(d_veh, 2),
                density_pce_per_km=round(d_pce, 2),
                class_counts=dict(sorted(per_lane_classes[lname].items())),
                congestion_level=classify_congestion(d_pce),
                center_vehicle_count=center_lane_counts[lname] if compare_mode else None,
            )

        result = FrameDensityResult(
            frame_index=frame_index,
            source_name=source_name,
            anchor_mode=self.anchor_mode,
            total_detections=len(detections),
            roi_vehicle_count=roi_count,
            smoothed_count=round(smoothed_count, 2),
            pce_count=round(pce_total, 2),
            smoothed_pce_count=round(smoothed_pce, 2),
            unique_tracked_vehicles=len(self.seen_track_ids),
            road_length_m=round(road_length_m, 2),
            num_lanes=self.roi.num_lanes,
            density_veh_per_km=round(density_veh_per_km, 2),
            density_per_lane=round(density_per_lane, 2),
            pce_density_per_km=round(pce_density_per_km, 2),
            pce_density_per_lane=round(pce_density_per_lane, 2),
            congestion_level=congestion,
            class_counts=dict(sorted(class_counter.items())),
            lane_metrics=lane_metrics,
            center_roi_count=center_roi_count if compare_mode else None,
            center_vs_ground_mismatches=mismatches,
        )

        annotated = (
            self.annotate(frame, detections, primary_lanes, center_lanes, shifted_flags, result)
            if draw
            else frame
        )
        return result, annotated

    def annotate(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        primary_lanes: List[Optional[str]],
        center_lanes: List[Optional[str]],
        shifted_flags: List[bool],
        result: FrameDensityResult,
    ) -> np.ndarray:
        """Render lanes/ROI, ground vs center anchor shifts, vehicle classes, and density HUD."""
        canvas = frame.copy()
        h, w = canvas.shape[:2]

        overlay = canvas.copy()
        if self.roi.lanes:
            for idx, lane in enumerate(self.roi.lanes):
                color = LANE_COLORS[idx % len(LANE_COLORS)]
                lpoly = lane.scaled_polygon(w, h)
                cv2.fillPoly(overlay, [lpoly], color)
                cv2.polylines(canvas, [lpoly], isClosed=True, color=color, thickness=2)

                # Label each lane near its bottom edge.
                bot_pt = lpoly[np.argmax(lpoly[:, 1])]
                mean_x = int(np.mean(lpoly[lpoly[:, 1] >= np.max(lpoly[:, 1]) - 30][:, 0]))
                lm = result.lane_metrics.get(lane.name)
                short_name = lane.name.replace("lane_", "L")
                label_txt = f"{short_name}:{lm.vehicle_count}" if lm else short_name
                cv2.putText(
                    canvas,
                    label_txt,
                    (mean_x - 18, min(h - 10, int(bot_pt[1]) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    cv2.LINE_AA,
                )
        else:
            poly = self.roi.scaled_polygon(w, h)
            if poly is not None:
                cv2.fillPoly(overlay, [poly], (0, 180, 255))
                cv2.polylines(canvas, [poly], isClosed=True, color=(0, 215, 255), thickness=2)

        cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0, canvas)
        length_line = np.round(self.roi.scaled_length_line(w, h)).astype(np.int32)
        cv2.polylines(canvas, [length_line], isClosed=False, color=(255, 255, 0), thickness=2)

        anchor_for_dot = "center" if self.anchor_mode == "center" else "ground"
        for det, p_lane, c_lane, shifted in zip(
            detections, primary_lanes, center_lanes, shifted_flags
        ):
            inside = p_lane is not None
            if shifted:
                box_color = (0, 215, 255)
            elif inside:
                box_color = (40, 220, 60)
            else:
                box_color = (150, 150, 150)

            p1 = (int(round(det.x1)), int(round(det.y1)))
            p2 = (int(round(det.x2)), int(round(det.y2)))
            cv2.rectangle(canvas, p1, p2, box_color, 2)

            ax, ay = det.anchor_point(anchor_for_dot)
            cv2.circle(canvas, (int(round(ax)), int(round(ay))), 4, box_color, -1)

            if shifted:
                cx, cy = det.center_point
                gx, gy = det.ground_point
                c_pt = (int(round(cx)), int(round(cy)))
                g_pt = (int(round(gx)), int(round(gy)))
                cv2.line(canvas, c_pt, g_pt, (0, 255, 255), 2)
                cv2.drawMarker(
                    canvas, c_pt, (0, 0, 255), markerType=cv2.MARKER_TILTED_CROSS, markerSize=10, thickness=2
                )
                cv2.circle(canvas, g_pt, 5, (0, 255, 0), -1)

            tag = f"{det.class_name}"
            if det.track_id is not None:
                tag += f" #{det.track_id}"
            if p_lane and p_lane != "road_area":
                tag += f" [{p_lane.replace('lane_', 'L')}]"
            if shifted:
                c_tag = c_lane.replace("lane_", "L") if c_lane else "out"
                g_tag = p_lane.replace("lane_", "L") if p_lane else "out"
                tag += f" ({c_tag}->{g_tag})"

            cv2.putText(
                canvas,
                tag,
                (p1[0], max(16, p1[1] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                box_color,
                1,
                cv2.LINE_AA,
            )

        cls_summary = ", ".join(f"{k}:{v}" for k, v in result.class_counts.items()) or "none"
        hud_lines = [
            f"Vehicles: {result.roi_vehicle_count} | PCE: {result.pce_count:.1f} | Mode: {result.anchor_mode}",
            f"Calibrated Length: {result.road_length_m:.1f} m ({result.num_lanes} lanes)",
            f"Raw Density: {result.density_veh_per_km:.1f} veh/km ({result.density_per_lane:.1f}/lane)",
            f"PCE Density: {result.pce_density_per_km:.1f} PCE/km ({result.pce_density_per_lane:.1f}/lane)",
            f"Classes: {cls_summary} | {result.congestion_level}",
        ]
        if result.anchor_mode == "compare":
            hud_lines.append(
                f"Center ROI: {result.center_roi_count} vs Ground ROI: {result.roi_vehicle_count} "
                f"(Shifted: {result.center_vs_ground_mismatches})"
            )
        if result.unique_tracked_vehicles > 0:
            hud_lines.append(f"Unique Tracked IDs: {result.unique_tracked_vehicles}")

        box_w = 560
        box_h = 25 * len(hud_lines) + 18
        cv2.rectangle(canvas, (10, 10), (10 + box_w, 10 + box_h), (20, 20, 20), -1)
        cv2.rectangle(canvas, (10, 10), (10 + box_w, 10 + box_h), (0, 215, 255), 1)
        for idx, text in enumerate(hud_lines):
            cv2.putText(
                canvas,
                text,
                (20, 33 + idx * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return canvas
