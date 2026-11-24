"""Six-stage video-to-physics evaluation pipeline for Wan outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

try:
    from video_physical.benchmark import compute_gravity_metrics
except ModuleNotFoundError:  # pragma: no cover - direct package-local execution fallback
    from benchmark import compute_gravity_metrics


def generate_video(
    prompt: str,
    output_video: Path,
    model_dir: Path,
    seed: int = 11,
    height: int = 480,
    width: int = 832,
    num_frames: int = 17,
    num_inference_steps: int = 20,
    fps: int = 8,
) -> Path:
    """Stage 1: generate a video with the locally available Wan checkpoint."""
    try:
        import torch
        from diffusers import WanPipeline
        from diffusers.utils import export_to_video
    except ImportError as exc:
        raise RuntimeError("Wan generation requires torch, diffusers, and video dependencies.") from exc
    if not model_dir.exists():
        raise FileNotFoundError(f"Wan model directory does not exist: {model_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("Wan generation requires CUDA; analyze an existing video on CPU instead.")
    output_video.parent.mkdir(parents=True, exist_ok=True)
    pipe = WanPipeline.from_pretrained(str(model_dir), torch_dtype=torch.float16).to("cuda")
    result = pipe(
        prompt=prompt,
        negative_prompt="blurry, distorted, extra objects, scene cuts, teleportation",
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        guidance_scale=5.0,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    )
    export_to_video(result.frames[0], str(output_video), fps=fps)
    return output_video


def extract_frames(video_path: Path, frames_dir: Path) -> Dict[str, Any]:
    """Stage 2: extract numbered PNG frames and video metadata."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Unable to open video: {video_path}")
    frames_dir.mkdir(parents=True, exist_ok=True)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 8.0)
    frame_paths: List[str] = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame_path = frames_dir / f"frame_{index:06d}.png"
        if not cv2.imwrite(str(frame_path), frame):
            raise RuntimeError(f"Unable to write frame: {frame_path}")
        frame_paths.append(str(frame_path))
        index += 1
    capture.release()
    if not frame_paths:
        raise ValueError(f"Video contains no readable frames: {video_path}")
    return {"video": str(video_path), "fps": fps, "frame_count": len(frame_paths), "frames": frame_paths}


def segment_object(frame: np.ndarray, min_area_ratio: float = 0.0005) -> Optional[Dict[str, Any]]:
    """Stage 3: segment the largest saturated foreground component."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 55, 35]), np.array([179, 255, 255]))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    height, width = frame.shape[:2]
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area < height * width * min_area_ratio:
        return None
    x, y, box_width, box_height = cv2.boundingRect(contour)
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None
    return {
        "bbox": [int(x), int(y), int(box_width), int(box_height)],
        "centroid": [float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"])],
        "area": area,
        "confidence": min(1.0, area / (height * width * 0.05)),
    }


def detect_objects_color(frame_paths: Sequence[str]) -> List[Optional[Dict[str, Any]]]:
    """Run the dependency-light saturated-foreground detector."""
    detections: List[Optional[Dict[str, Any]]] = []
    for frame_path in frame_paths:
        frame = cv2.imread(frame_path)
        detections.append(None if frame is None else segment_object(frame))
    return detections


def detect_objects_yolo(
    frame_paths: Sequence[str],
    model_path: str = "yolo11n-seg.pt",
    confidence: float = 0.25,
    device: Optional[str] = None,
    target_classes: Optional[Sequence[str]] = ("sports ball",),
) -> List[Optional[Dict[str, Any]]]:
    """Run Ultralytics YOLO detection/segmentation on each frame.

    The model is loaded once and the highest-confidence detection per frame is
    selected. ``model_path`` may be a local checkpoint or an Ultralytics model
    name, which Ultralytics will download on first use.
    """
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("YOLO detection requires the ultralytics package.") from exc

    model = YOLO(model_path)
    detections: List[Optional[Dict[str, Any]]] = []
    for frame_path in frame_paths:
        results = model.predict(frame_path, conf=confidence, device=device, verbose=False)
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            detections.append(None)
            continue
        scores = result.boxes.conf.detach().cpu().numpy()
        class_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
        class_names = [result.names.get(class_id, str(class_id)) for class_id in class_ids]
        candidates = [
            index for index, class_name in enumerate(class_names)
            if not target_classes or class_name in target_classes
        ]
        if not candidates:
            detections.append(None)
            continue
        selected = max(candidates, key=lambda index: float(scores[index]))
        box = result.boxes.xyxy[selected].detach().cpu().numpy().tolist()
        x1, y1, x2, y2 = box
        frame = cv2.imread(frame_path)
        if frame is None:
            detections.append(None)
            continue
        mask_area = float(max(0.0, (x2 - x1) * (y2 - y1)))
        mask = None
        if result.masks is not None and len(result.masks) > selected:
            mask = result.masks.data[selected].detach().cpu().numpy()
            mask_area = float(mask.sum())
        class_id = int(result.boxes.cls[selected].detach().cpu().item())
        class_name = result.names.get(class_id, str(class_id))
        detections.append({
            "bbox": [int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1))],
            "centroid": [float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)],
            "area": mask_area,
            "confidence": float(scores[selected]),
            "class_id": class_id,
            "class_name": class_name,
            "segmentation": mask is not None,
        })
    return detections


def detect_objects(
    frame_paths: Sequence[str],
    detector: str = "color",
    model_path: str = "yolo11n-seg.pt",
    confidence: float = 0.25,
    device: Optional[str] = None,
    target_classes: Optional[Sequence[str]] = ("sports ball",),
) -> List[Optional[Dict[str, Any]]]:
    """Stage 3: detect/segment objects using ``color`` or ``yolo``."""
    if detector == "color":
        return detect_objects_color(frame_paths)
    if detector == "yolo":
        return detect_objects_yolo(frame_paths, model_path, confidence, device, target_classes)
    raise ValueError(f"Unsupported detector: {detector}. Choose color or yolo.")


def track_centroids(detections: Sequence[Optional[Dict[str, Any]]], max_jump: float = 160.0) -> List[Optional[Dict[str, Any]]]:
    """Stage 4: associate detections frame-to-frame by centroid continuity."""
    tracked: List[Optional[Dict[str, Any]]] = []
    previous: Optional[np.ndarray] = None
    track_id = 0
    for detection in detections:
        if detection is None:
            tracked.append(None)
            continue
        centroid = np.asarray(detection["centroid"], dtype=float)
        if previous is not None and float(np.linalg.norm(centroid - previous)) > max_jump:
            track_id += 1
        item = dict(detection)
        item["track_id"] = track_id
        tracked.append(item)
        previous = centroid
    return tracked


def extract_trajectory(tracked: Sequence[Optional[Dict[str, Any]]], fps: float) -> Dict[str, Any]:
    """Stage 5: convert pixel centroids to time and image-coordinate trajectories."""
    frames: List[int] = []
    times: List[float] = []
    x_positions: List[float] = []
    y_positions: List[float] = []
    object_scales: List[float] = []
    for frame_index, item in enumerate(tracked):
        if item is None:
            continue
        x, y = item["centroid"]
        frames.append(frame_index)
        times.append(frame_index / fps)
        x_positions.append(float(x))
        y_positions.append(float(-y))
        box_width, box_height = item["bbox"][2:]
        object_scales.append(float(max(box_width, box_height)))
    scale_mean = float(np.mean(object_scales)) if object_scales else 0.0
    scale_cv = float(np.std(object_scales) / scale_mean) if scale_mean else 0.0
    return {
        "frames": frames,
        "times": times,
        "x": x_positions,
        "y": y_positions,
        "object_scale_pixels": object_scales,
        "object_scale_coefficient_of_variation": scale_cv,
        "observations": len(frames),
    }


def fit_physics(trajectory: Dict[str, Any], target_gravity: float = 9.81) -> Dict[str, Any]:
    """Stage 6: fit the tracked vertical trajectory to a quadratic."""
    if trajectory["observations"] < 3:
        return {"status": "insufficient_observations", "observations": trajectory["observations"]}
    scale_cv = trajectory.get("object_scale_coefficient_of_variation", 0.0)
    metrics = compute_gravity_metrics(trajectory["times"], trajectory["y"], target_gravity)
    quality_flags: List[str] = []
    if scale_cv > 0.20:
        quality_flags.append("object_scale_inconsistent")
    if metrics["gravity_r2"] < 0.90:
        quality_flags.append("poor_ballistic_fit")
    if metrics["gravity_error"] > 0.50:
        quality_flags.append("gravity_estimate_implausible")
    return {
        "status": "quality_warning" if quality_flags else "ok",
        "quality_flags": quality_flags,
        **metrics,
    }


def render_physics_visualization(
    frame_paths: Sequence[str],
    tracked: Sequence[Optional[Dict[str, Any]]],
    trajectory: Dict[str, Any],
    physics: Dict[str, Any],
    output_dir: Path,
    fps: float,
    target_gravity: float = 9.81,
) -> Dict[str, Any]:
    """Render detections, observed trajectory, fitted curve, and parameters."""
    frames_dir = output_dir / "annotated_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    output_video = output_dir / "annotated_physics.mp4"
    observed_by_frame = {
        frame_index: (int(round(x)), int(round(-y)))
        for frame_index, x, y in zip(trajectory["frames"], trajectory["x"], trajectory["y"])
    }
    fit_points: List[tuple[int, int]] = []
    if physics.get("status") != "insufficient_observations":
        a = float(physics["quadratic_a"])
        b = float(physics["quadratic_b"])
        c = float(physics["quadratic_c"])
        for time_value in np.linspace(min(trajectory["times"]), max(trajectory["times"]), 80):
            x_value = float(np.interp(time_value, trajectory["times"], trajectory["x"]))
            y_value = -(a * time_value * time_value + b * time_value + c)
            fit_points.append((int(round(x_value)), int(round(y_value))))

    writer: Optional[cv2.VideoWriter] = None
    annotated_paths: List[str] = []
    for frame_index, frame_path in enumerate(frame_paths):
        frame = cv2.imread(frame_path)
        if frame is None:
            continue
        item = tracked[frame_index] if frame_index < len(tracked) else None
        if item is not None:
            x, y, width, height = item["bbox"]
            cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 220, 0), 2)
            centroid = tuple(int(round(value)) for value in item["centroid"])
            cv2.circle(frame, centroid, 5, (0, 0, 255), -1)
            label = item.get("class_name", "object")
            cv2.putText(frame, f"{label} {item['confidence']:.2f}", (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2, cv2.LINE_AA)
        observed_points = [
            observed_by_frame[index]
            for index in sorted(observed_by_frame)
            if index <= frame_index
        ]
        if len(observed_points) > 1:
            cv2.polylines(frame, [np.asarray(observed_points, dtype=np.int32)], False, (0, 0, 255), 2)
        if len(fit_points) > 1:
            cv2.polylines(frame, [np.asarray(fit_points, dtype=np.int32)], False, (255, 180, 0), 2)

        scale_cv = trajectory.get("object_scale_coefficient_of_variation", 0.0)
        status = physics.get("status", "unknown")
        flags = ", ".join(physics.get("quality_flags", [])) or "none"
        lines = [
            f"frame {frame_index}  t={frame_index / fps:.2f}s",
            f"g_est={physics.get('estimated_gravity', float('nan')):.2f}  target={target_gravity:.2f}",
            f"g_error={physics.get('gravity_error', float('nan')):.3f}  R2={physics.get('gravity_r2', float('nan')):.3f}",
            f"scale_CV={scale_cv:.3f}  status={status}",
            f"flags={flags}",
        ]
        panel_height = 26 * len(lines) + 16
        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (min(frame.shape[1] - 8, 560), panel_height), (20, 20, 20), -1)
        frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)
        for line_index, line in enumerate(lines):
            color = (0, 220, 0) if status == "ok" else (0, 180, 255)
            cv2.putText(frame, line, (18, 32 + line_index * 26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.58, color, 2, cv2.LINE_AA)

        annotated_path = frames_dir / f"frame_{frame_index:06d}.png"
        cv2.imwrite(str(annotated_path), frame)
        annotated_paths.append(str(annotated_path))
        if writer is None:
            height, width = frame.shape[:2]
            writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        writer.write(frame)
    if writer is not None:
        writer.release()
    return {"frames": annotated_paths, "video": str(output_video), "frame_count": len(annotated_paths)}


def run_video_pipeline(
    video_path: Path,
    output_dir: Path,
    target_gravity: float = 9.81,
    detector: str = "color",
    detector_model: str = "yolo11n-seg.pt",
    detector_confidence: float = 0.25,
    detector_device: Optional[str] = None,
    target_classes: Optional[Sequence[str]] = ("sports ball",),
) -> Dict[str, Any]:
    """Run stages 2-6 on an existing video and write a JSON result."""
    extraction = extract_frames(video_path, output_dir / "frames")
    detections = detect_objects(
        extraction["frames"], detector, detector_model, detector_confidence, detector_device, target_classes
    )
    tracked = track_centroids(detections)
    trajectory = extract_trajectory(tracked, extraction["fps"])
    physics = fit_physics(trajectory, target_gravity)
    visualization = render_physics_visualization(
        extraction["frames"], tracked, trajectory, physics, output_dir, extraction["fps"], target_gravity
    )
    result = {"stages": {
        "video_generation": "external_or_optional",
        "frame_extraction": extraction,
        "object_detection_segmentation": {
            "backend": detector,
            "model": detector_model if detector == "yolo" else None,
            "target_classes": list(target_classes) if target_classes else [],
            "detections": detections,
        },
        "object_tracking": tracked,
        "trajectory_extraction": trajectory,
        "physics_fitting": physics,
        "visualization": visualization,
    }}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pipeline_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the six-stage Wan video physics pipeline.")
    parser.add_argument("--video", type=Path, help="Existing MP4 to analyze.")
    parser.add_argument("--model-dir", type=Path, default=Path("/home/vault/v123be/v123be36/Wan2.2-1.3B-Diffusers"))
    parser.add_argument("--prompt", default="A red ball is released above a flat floor and falls vertically.")
    parser.add_argument("--action", default="unspecified", help="Action label stored in the result metadata.")
    parser.add_argument("--generate", action="store_true", help="Generate with local Wan before analysis.")
    parser.add_argument("--output-dir", type=Path, default=Path("video_physical/results/video_pipeline"))
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--num-frames", type=int, default=49, help="Number of frames to generate.")
    parser.add_argument("--fps", type=int, default=8, help="Output video frame rate.")
    parser.add_argument("--inference-steps", type=int, default=20, help="Wan denoising steps.")
    parser.add_argument("--detector", choices=["color", "yolo"], default="color")
    parser.add_argument("--detector-model", default="yolo11n-seg.pt")
    parser.add_argument("--detector-confidence", type=float, default=0.25)
    parser.add_argument("--detector-device", default=None)
    parser.add_argument("--target-classes", default="sports ball", help="Comma-separated YOLO class names to track.")
    args = parser.parse_args()
    video_path = args.video
    if args.generate:
        video_path = generate_video(
            args.prompt,
            args.output_dir / "generated.mp4",
            args.model_dir,
            seed=args.seed,
            num_frames=args.num_frames,
            num_inference_steps=args.inference_steps,
            fps=args.fps,
        )
    if video_path is None:
        parser.error("provide --video or use --generate")
    result = run_video_pipeline(
        video_path,
        args.output_dir,
        detector=args.detector,
        detector_model=args.detector_model,
        detector_confidence=args.detector_confidence,
        detector_device=args.detector_device,
        target_classes=tuple(name.strip() for name in args.target_classes.split(",") if name.strip()),
    )
    result["action"] = args.action
    result["prompt"] = args.prompt if args.generate else None
    (args.output_dir / "pipeline_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output_dir / "pipeline_results.json"), "physics": result["stages"]["physics_fitting"]}, indent=2))


if __name__ == "__main__":
    main()