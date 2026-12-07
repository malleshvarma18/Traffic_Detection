import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from traffic_density.detector import (
    BaseDetector,
    UltralyticsDetector,
    YoloLabelFileDetector,
    Yolov5LocalDetector,
)
from traffic_density.estimator import FrameDensityResult, TrafficDensityEstimator
from traffic_density.geometry import CameraGeometry, RoadROI

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_pce_weights(pce_arg: Optional[str]) -> Optional[Dict[str, float]]:
    if not pce_arg:
        return None
    p = Path(pce_arg)
    if p.is_file():
        with open(p, "r", encoding="utf-8") as f:
            return {str(k).lower(): float(v) for k, v in json.load(f).items()}
    weights: Dict[str, float] = {}
    for pair in pce_arg.split(","):
        if "=" in pair:
            k, v = pair.split("=", 1)
            weights[k.strip().lower()] = float(v.strip())
    return weights or None


def build_detector(args: argparse.Namespace) -> BaseDetector:
    classes = [int(c) for c in args.classes] if args.classes is not None else None
    if args.backend == "labels":
        if not args.labels_dir:
            raise ValueError("--labels_dir is required when --backend labels")
        return YoloLabelFileDetector(labels_dir=args.labels_dir, classes=classes)

    if args.backend == "yolov5":
        yolov5_dir = args.yolov5_dir or str(REPO_ROOT.parent / "yolov5")
        weights = args.weights or str(Path(yolov5_dir) / "yolov5s.pt")
        return Yolov5LocalDetector(
            yolov5_dir=yolov5_dir,
            weights=weights,
            conf=args.conf,
            imgsz=args.imgsz,
            classes=classes,
        )

    if args.backend == "ultralytics":
        weights = args.weights or "yolo11n.pt"
        return UltralyticsDetector(
            weights=weights,
            conf=args.conf,
            imgsz=args.imgsz,
            classes=classes,
            track=args.track,
            tracker=args.tracker,
            device=args.device,
        )

    raise ValueError(f"Unsupported backend: {args.backend}")


def save_summary(results: List[FrameDensityResult], save_dir: Path) -> None:
    if not results:
        return

    csv_fields = [
        "frame_index",
        "source_name",
        "anchor_mode",
        "total_detections",
        "roi_vehicle_count",
        "smoothed_count",
        "pce_count",
        "smoothed_pce_count",
        "unique_tracked_vehicles",
        "road_length_m",
        "num_lanes",
        "density_veh_per_km",
        "density_per_lane",
        "pce_density_per_km",
        "pce_density_per_lane",
        "congestion_level",
        "class_counts",
        "center_roi_count",
        "center_vs_ground_mismatches",
    ]
    with open(save_dir / "density_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in results:
            d = row.to_dict()
            d["class_counts"] = json.dumps(d["class_counts"])
            writer.writerow({k: d[k] for k in csv_fields})

    if results[0].lane_metrics:
        lane_fields = [
            "frame_index",
            "source_name",
            "lane_name",
            "length_m",
            "vehicle_count",
            "center_vehicle_count",
            "pce_count",
            "density_veh_per_km",
            "density_pce_per_km",
            "congestion_level",
            "class_counts",
        ]
        with open(save_dir / "lane_summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=lane_fields)
            writer.writeheader()
            for row in results:
                for lm in row.lane_metrics.values():
                    writer.writerow(
                        {
                            "frame_index": row.frame_index,
                            "source_name": row.source_name,
                            "lane_name": lm.lane_name,
                            "length_m": lm.length_m,
                            "vehicle_count": lm.vehicle_count,
                            "center_vehicle_count": lm.center_vehicle_count,
                            "pce_count": lm.pce_count,
                            "density_veh_per_km": lm.density_veh_per_km,
                            "density_pce_per_km": lm.density_pce_per_km,
                            "congestion_level": lm.congestion_level,
                            "class_counts": json.dumps(lm.class_counts),
                        }
                    )

    if results[0].anchor_mode == "compare":
        cmp_fields = [
            "frame_index",
            "source_name",
            "total_detections",
            "center_roi_count",
            "ground_roi_count",
            "center_vs_ground_mismatches",
        ]
        with open(save_dir / "anchor_comparison.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cmp_fields)
            writer.writeheader()
            for row in results:
                writer.writerow(
                    {
                        "frame_index": row.frame_index,
                        "source_name": row.source_name,
                        "total_detections": row.total_detections,
                        "center_roi_count": row.center_roi_count,
                        "ground_roi_count": row.roi_vehicle_count,
                        "center_vs_ground_mismatches": row.center_vs_ground_mismatches,
                    }
                )

    avg_count = sum(r.roi_vehicle_count for r in results) / len(results)
    avg_pce = sum(r.pce_count for r in results) / len(results)
    max_count = max(r.roi_vehicle_count for r in results)
    avg_density = sum(r.density_veh_per_km for r in results) / len(results)
    avg_density_lane = sum(r.density_per_lane for r in results) / len(results)
    avg_pce_density = sum(r.pce_density_per_km for r in results) / len(results)
    avg_pce_lane = sum(r.pce_density_per_lane for r in results) / len(results)
    total_mismatches = sum(r.center_vs_ground_mismatches for r in results)

    summary = {
        "frames_processed": len(results),
        "anchor_mode": results[0].anchor_mode,
        "road_length_m": results[0].road_length_m,
        "num_lanes": results[0].num_lanes,
        "mean_roi_vehicle_count": round(avg_count, 2),
        "mean_pce_count": round(avg_pce, 2),
        "max_roi_vehicle_count": max_count,
        "mean_density_veh_per_km": round(avg_density, 2),
        "mean_density_per_lane": round(avg_density_lane, 2),
        "mean_pce_density_per_km": round(avg_pce_density, 2),
        "mean_pce_density_per_lane": round(avg_pce_lane, 2),
        "total_center_vs_ground_mismatches": total_mismatches,
        "unique_tracked_vehicles": results[-1].unique_tracked_vehicles,
        "frames": [r.to_dict() for r in results],
    }
    with open(save_dir / "density_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def run_on_images(
    image_paths: List[Path],
    detector: BaseDetector,
    estimator: TrafficDensityEstimator,
    save_dir: Path,
    view: bool,
) -> List[FrameDensityResult]:
    results: List[FrameDensityResult] = []
    for idx, img_path in enumerate(image_paths):
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"Warning: skipping unreadable image {img_path}")
            continue
        detections = detector.detect(frame, image_name=img_path.name)
        res, annotated = estimator.process_frame(frame, detections, idx, img_path.name)
        results.append(res)

        cv2.imwrite(str(save_dir / img_path.name), annotated)
        extra = (
            f" | shifted={res.center_vs_ground_mismatches}"
            if res.anchor_mode == "compare"
            else ""
        )
        print(
            f"[{img_path.name}] count={res.roi_vehicle_count}/{res.total_detections} | "
            f"PCE={res.pce_count:.1f} | len={res.road_length_m:.1f}m | "
            f"raw={res.density_veh_per_km:.1f} veh/km | pce={res.pce_density_per_lane:.1f} PCE/km/lane | "
            f"{res.congestion_level}{extra}"
        )
        if view:
            cv2.imshow("Traffic Density Estimation", annotated)
            if cv2.waitKey(0) & 0xFF in (27, ord("q")):
                break

    if view:
        cv2.destroyAllWindows()
    return results


def run_on_video(
    source: str,
    detector: BaseDetector,
    estimator: TrafficDensityEstimator,
    save_dir: Path,
    view: bool,
    max_frames: Optional[int],
) -> List[FrameDensityResult]:
    cap_source = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video/stream source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_video_path = save_dir / "density_output.mp4"
    writer = cv2.VideoWriter(
        str(out_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    results: List[FrameDensityResult] = []
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            detections = detector.detect(frame)
            res, annotated = estimator.process_frame(
                frame, detections, frame_idx, f"frame_{frame_idx:06d}"
            )
            results.append(res)
            writer.write(annotated)

            if frame_idx % 30 == 0:
                print(
                    f"[Frame {frame_idx}] count={res.roi_vehicle_count} | PCE={res.pce_count:.1f} | "
                    f"pce_density={res.pce_density_per_lane:.1f} PCE/km/lane | {res.congestion_level}"
                )

            if view:
                cv2.imshow("Traffic Density Estimation", annotated)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break

            frame_idx += 1
            if max_frames is not None and frame_idx >= max_frames:
                break
    finally:
        cap.release()
        writer.release()
        if view:
            cv2.destroyAllWindows()

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Per-lane, PCE-weighted traffic density estimation from calibrated CCTV cameras."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=str(REPO_ROOT / "examples" / "vehicle_detection" / "images"),
        help="Image file, directory of images, video file, webcam index, or RTSP URL.",
    )
    parser.add_argument(
        "--calib_json",
        type=str,
        default=str(
            REPO_ROOT / "examples" / "camera_calibration" / "K109F" / "outputs" / "pf_results.json"
        ),
        help="Path to pf_results.json generated by camera_calibration/main.py.",
    )
    parser.add_argument("--calib_width", type=int, default=320, help="Calibration image width.")
    parser.add_argument("--calib_height", type=int, default=240, help="Calibration image height.")
    parser.add_argument(
        "--roi_json",
        type=str,
        default=str(REPO_ROOT / "examples" / "traffic_density" / "K109F_roi.json"),
        help="labelme JSON defining lane_* / road_area polygons and optional length lines.",
    )
    parser.add_argument(
        "--num_lanes",
        type=int,
        default=None,
        help="Override number of lanes (defaults to count of lane_* polygons in roi_json, else 1).",
    )
    parser.add_argument(
        "--anchor",
        type=str,
        choices=["ground", "center", "compare"],
        default="ground",
        help="Vehicle anchor point: 'ground' (bottom-center fix), 'center' (base paper), or 'compare'.",
    )
    parser.add_argument(
        "--pce_weights",
        type=str,
        default=None,
        help="Optional JSON file path or 'car=1.0,bus=2.5,truck=2.5,motorcycle=0.5' override.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["labels", "yolov5", "ultralytics"],
        default="labels",
        help="Detection backend: precomputed YOLO .txt labels, local yolov5, or ultralytics.",
    )
    parser.add_argument(
        "--labels_dir",
        type=str,
        default=str(REPO_ROOT / "examples" / "vehicle_detection" / "outputs" / "labels"),
        help="Directory of YOLO .txt label files when --backend labels.",
    )
    parser.add_argument("--yolov5_dir", type=str, default=None, help="Path to local yolov5 repo.")
    parser.add_argument("--weights", type=str, default=None, help="Model weights path or name.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference size.")
    parser.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=None,
        help="Optional class IDs to count (auto-selects COCO vehicles when omitted).",
    )
    parser.add_argument(
        "--track",
        action="store_true",
        help="Enable multi-object tracking (ByteTrack/BoT-SORT) for --backend ultralytics.",
    )
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", help="Ultralytics tracker config.")
    parser.add_argument("--device", type=str, default="", help="Inference device, e.g. '0' or 'cpu'.")
    parser.add_argument(
        "--smooth_window",
        type=int,
        default=1,
        help="Rolling window (frames) for smoothing vehicle counts (use e.g. 15 for video).",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=str(REPO_ROOT / "examples" / "traffic_density" / "outputs"),
        help="Directory to write annotated outputs and summary CSV/JSON files.",
    )
    parser.add_argument("--max_frames", type=int, default=None, help="Optional max video frames.")
    parser.add_argument("--view", action="store_true", help="Display live annotated frames.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    geometry = CameraGeometry.from_pf_results(
        args.calib_json, calib_width=args.calib_width, calib_height=args.calib_height
    )
    roi = RoadROI.from_labelme_json(args.roi_json, num_lanes=args.num_lanes)
    detector = build_detector(args)
    estimator = TrafficDensityEstimator(
        geometry=geometry,
        roi=roi,
        smooth_window=args.smooth_window,
        anchor_mode=args.anchor,
        pce_weights=parse_pce_weights(args.pce_weights),
    )

    src_path = Path(args.source)
    if src_path.is_dir():
        images = sorted(p for p in src_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not images:
            raise FileNotFoundError(f"No images found in {src_path}")
        results = run_on_images(images, detector, estimator, save_dir, args.view)
    elif src_path.is_file() and src_path.suffix.lower() in IMAGE_EXTS:
        results = run_on_images([src_path], detector, estimator, save_dir, args.view)
    else:
        results = run_on_video(
            args.source, detector, estimator, save_dir, args.view, args.max_frames
        )

    save_summary(results, save_dir)
    print(f"Saved outputs and summary to: {save_dir}")


if __name__ == "__main__":
    main()
