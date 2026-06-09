from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


MOTIONS = [
    "idle",
    "walk",
    "run",
    "jump",
    "punch",
    "kick",
    "special",
    "guard",
    "hit",
    "knockdown",
    "down",
    "getup",
    "victory",
    "unknown",
]


@dataclass
class Frame:
    id: str
    row_id: int
    col_id: int
    bbox: tuple[int, int, int, int]
    area: int
    entity_id: str = ""


@dataclass
class AnalyzeResult:
    output_dir: Path
    preview_html: Path
    frame_count: int
    entity_count: int


class DebugLog:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def section(self, title: str) -> None:
        self.lines.append("")
        self.lines.append(f"## {title}")

    def add(self, message: str) -> None:
        self.lines.append(message)

    def kv(self, key: str, value: Any) -> None:
        self.lines.append(f"{key}: {value}")

    def write(self, path: Path) -> None:
        path.write_text("\n".join(self.lines).strip() + "\n", encoding="utf-8")


def analyze_sheet(
    input_path: Path,
    out_dir: Path | None = None,
    *,
    bg_threshold: int = 30,
    dilate_size: int = 7,
    dilate_iter: int = 2,
    min_area_ratio: float = 0.0005,
    cluster_threshold: float = 0.42,
    single_character: bool = False,
) -> AnalyzeResult:
    debug = DebugLog()
    input_path = input_path.resolve()
    if out_dir is None:
        out_dir = Path("output") / _slug(input_path.stem)
    out_dir = out_dir.resolve()
    _ensure_clean_output(out_dir)
    debug.section("Run")
    debug.kv("input", input_path)
    debug.kv("output", out_dir)
    debug.kv("bg_threshold", bg_threshold)
    debug.kv("dilate_size", dilate_size)
    debug.kv("dilate_iter", dilate_iter)
    debug.kv("min_area_ratio", min_area_ratio)
    debug.kv("cluster_threshold", cluster_threshold)
    debug.kv("single_character", single_character)

    image = Image.open(input_path).convert("RGBA")
    rgba = np.array(image)
    debug.kv("image_size", f"{image.width}x{image.height}")
    debug.kv("image_mode", image.mode)
    mask = foreground_mask(rgba, bg_threshold)
    debug.section("Foreground Mask")
    debug.kv("foreground_pixels", int(np.count_nonzero(mask)))
    debug.kv("foreground_ratio", f"{np.count_nonzero(mask) / mask.size:.6f}")
    frames, warnings = slice_frames(mask, rgba.shape[1], rgba.shape[0], dilate_size, dilate_iter, min_area_ratio, debug)

    if single_character:
        clusters = {"character_01": frames}
        for frame in frames:
            frame.entity_id = "character_01"
        debug.section("Clustering")
        debug.add("Skipped clustering because --single-character was set.")
    else:
        clusters = cluster_frames(frames, rgba, cluster_threshold, debug)

    entities = describe_entities(clusters, rgba, debug)
    write_stage_outputs(out_dir, input_path, image, rgba, mask, frames, entities, warnings)
    package_entities(out_dir, input_path, image, frames, entities, debug)
    write_preview(out_dir, input_path, entities)
    debug.section("Warnings")
    if warnings:
        for warning in warnings:
            debug.add(warning)
    else:
        debug.add("None")
    debug.section("Output")
    debug.kv("frame_count", len(frames))
    debug.kv("entity_count", len(entities))
    debug.kv("preview_html", out_dir / "preview.html")
    debug.write(out_dir / "debug.log")
    return AnalyzeResult(out_dir, out_dir / "preview.html", len(frames), len(entities))


def foreground_mask(rgba: np.ndarray, threshold: int) -> np.ndarray:
    alpha = rgba[:, :, 3]
    if np.any(alpha < 255):
        return (alpha > 0).astype(np.uint8) * 255

    rgb = rgba[:, :, :3].astype(np.int16)
    corners = np.array([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]])
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb - bg, axis=2)
    return (dist > threshold).astype(np.uint8) * 255


def slice_frames(
    mask: np.ndarray,
    sheet_w: int,
    sheet_h: int,
    dilate_size: int,
    dilate_iter: int,
    min_area_ratio: float,
    debug: DebugLog | None = None,
) -> tuple[list[Frame], list[str]]:
    if debug:
        debug.section("Slicer")
    warnings: list[str] = []
    kernel = np.ones((max(1, dilate_size), max(1, dilate_size)), np.uint8)
    joined = cv2.dilate(mask, kernel, iterations=max(0, dilate_iter))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(8, int(sheet_w * sheet_h * min_area_ratio))
    if debug:
        debug.kv("contour_count_raw", len(contours))
        debug.kv("min_area", min_area)
    boxes: list[tuple[int, int, int, int, int]] = []
    rejected = 0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = int(cv2.contourArea(contour))
        if area >= min_area and w > 2 and h > 2:
            boxes.append((x, y, w, h, area))
        else:
            rejected += 1

    if debug:
        debug.kv("accepted_boxes_before_split", len(boxes))
        debug.kv("rejected_contours", rejected)
        for index, (x, y, w, h, area) in enumerate(sorted(boxes, key=lambda b: (b[1], b[0]))):
            debug.add(f"box_before_split[{index:03d}]: x={x} y={y} w={w} h={h} area={area}")

    boxes = _split_wide_boxes(boxes, mask, warnings, debug)
    rows = _group_rows(boxes, debug)
    frames: list[Frame] = []
    for row_id, row in enumerate(rows):
        for col_id, (x, y, w, h, area) in enumerate(sorted(row, key=lambda b: b[0])):
            frames.append(Frame(f"f{row_id:02d}_{col_id:02d}", row_id, col_id, (x, y, w, h), area))
    if debug:
        debug.kv("frame_count", len(frames))
        for frame in frames:
            x, y, w, h = frame.bbox
            debug.add(f"frame: id={frame.id} row={frame.row_id} col={frame.col_id} bbox=({x},{y},{w},{h}) area={frame.area}")
    return frames, warnings


def _split_wide_boxes(
    boxes: list[tuple[int, int, int, int, int]],
    mask: np.ndarray,
    warnings: list[str],
    debug: DebugLog | None = None,
) -> list[tuple[int, int, int, int, int]]:
    if not boxes:
        return boxes
    widths = np.array([b[2] for b in boxes], dtype=np.float32)
    median_w = float(np.median(widths))
    if debug:
        debug.kv("median_box_width_before_split", f"{median_w:.2f}")
    result: list[tuple[int, int, int, int, int]] = []
    for x, y, w, h, area in boxes:
        if median_w > 0 and w > median_w * 1.9:
            crop = mask[y : y + h, x : x + w] > 0
            projection = crop.sum(axis=0)
            valleys = np.where(projection < max(2, h * 0.04))[0]
            cuts = _choose_cuts(valleys, w, median_w)
            if debug:
                debug.add(
                    f"wide_box_candidate: x={x} y={y} w={w} h={h} area={area} "
                    f"valley_columns={len(valleys)} cuts={cuts}"
                )
            if cuts:
                start = 0
                for cut in cuts + [w]:
                    part = crop[:, start:cut]
                    ys, xs = np.where(part)
                    if len(xs) > 0:
                        px = x + start + int(xs.min())
                        py = y + int(ys.min())
                        pw = int(xs.max() - xs.min() + 1)
                        ph = int(ys.max() - ys.min() + 1)
                        result.append((px, py, pw, ph, pw * ph))
                        if debug:
                            debug.add(f"wide_box_split_part: x={px} y={py} w={pw} h={ph} area={pw * ph}")
                    start = cut
                continue
            warnings.append(f"Wide frame could not be split at x={x}, y={y}, w={w}, h={h}")
        result.append((x, y, w, h, area))
    if debug:
        debug.kv("boxes_after_split", len(result))
    return result


def _choose_cuts(valleys: np.ndarray, width: int, median_w: float) -> list[int]:
    if valleys.size == 0:
        return []
    groups: list[list[int]] = []
    current: list[int] = [int(valleys[0])]
    for value in valleys[1:]:
        value = int(value)
        if value == current[-1] + 1:
            current.append(value)
        else:
            groups.append(current)
            current = [value]
    groups.append(current)
    cuts = [int(np.mean(group)) for group in groups if median_w * 0.45 < np.mean(group) < width - median_w * 0.45]
    return [cut for cut in cuts if cut > 4 and width - cut > 4]


def _group_rows(
    boxes: list[tuple[int, int, int, int, int]],
    debug: DebugLog | None = None,
) -> list[list[tuple[int, int, int, int, int]]]:
    rows: list[list[tuple[int, int, int, int, int]]] = []
    for box in sorted(boxes, key=lambda b: (b[1] + b[3] / 2, b[0])):
        cy = box[1] + box[3] / 2
        placed = False
        for row in rows:
            row_cy = np.mean([b[1] + b[3] / 2 for b in row])
            row_h = np.median([b[3] for b in row])
            if abs(cy - row_cy) <= max(10, row_h * 0.55):
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])
    if debug:
        debug.kv("row_count", len(rows))
        for row_index, row in enumerate(rows):
            ordered = sorted(row, key=lambda b: b[0])
            centers = [round(b[1] + b[3] / 2, 2) for b in ordered]
            heights = [b[3] for b in ordered]
            debug.add(
                f"row[{row_index:02d}]: count={len(row)} "
                f"cy_mean={float(np.mean(centers)):.2f} h_median={float(np.median(heights)):.2f} "
                f"boxes={[(b[0], b[1], b[2], b[3]) for b in ordered]}"
            )
    return rows


def cluster_frames(
    frames: list[Frame],
    rgba: np.ndarray,
    threshold: float,
    debug: DebugLog | None = None,
) -> dict[str, list[Frame]]:
    if debug:
        debug.section("Clustering")
        debug.kv("input_frames", len(frames))
        debug.kv("threshold", threshold)
    if not frames:
        return {}
    features = [_feature(frame, rgba) for frame in frames]
    clusters: list[list[int]] = [[i] for i in range(len(frames))]
    merge_count = 0
    while True:
        best: tuple[float, int, int] | None = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                dist = _cluster_distance(clusters[i], clusters[j], features, frames)
                if best is None or dist < best[0]:
                    best = (dist, i, j)
        if best is None or best[0] > threshold:
            if debug:
                if best is None:
                    debug.add("merge_stop: no candidate pairs")
                else:
                    debug.add(f"merge_stop: best_distance={best[0]:.4f} threshold={threshold}")
            break
        _, i, j = best
        if debug:
            ids_i = [frames[idx].id for idx in clusters[i]]
            ids_j = [frames[idx].id for idx in clusters[j]]
            debug.add(f"merge[{merge_count:03d}]: distance={best[0]:.4f} left={ids_i} right={ids_j}")
        clusters[i].extend(clusters[j])
        del clusters[j]
        merge_count += 1

    clusters.sort(key=lambda ids: min((frames[i].row_id, frames[i].col_id) for i in ids))
    named: dict[str, list[Frame]] = {}
    for n, ids in enumerate(clusters, start=1):
        entity_id = f"entity_{n:02d}"
        named[entity_id] = [frames[i] for i in sorted(ids, key=lambda idx: (frames[idx].row_id, frames[idx].col_id))]
        for frame in named[entity_id]:
            frame.entity_id = entity_id
        if debug:
            debug.add(
                f"cluster_result: {entity_id} count={len(named[entity_id])} "
                f"rows={sorted({frame.row_id for frame in named[entity_id]})} "
                f"frames={[frame.id for frame in named[entity_id]]}"
            )
    return named


def _feature(frame: Frame, rgba: np.ndarray) -> np.ndarray:
    x, y, w, h = frame.bbox
    crop = rgba[y : y + h, x : x + w]
    alpha = crop[:, :, 3] > 0
    if not np.any(alpha):
        hist = np.zeros(32, dtype=np.float32)
    else:
        rgb = crop[:, :, :3][alpha].astype(np.uint8).reshape(-1, 1, 3)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).reshape(-1, 3)
        hist, _ = np.histogramdd(hsv, bins=(16, 2, 1), range=((0, 180), (0, 256), (0, 256)))
        hist = hist.astype(np.float32).flatten()
        hist /= max(1e-6, float(hist.sum()))
    return np.concatenate([hist, np.array([h, w / max(1, h)], dtype=np.float32)])


def _cluster_distance(a: list[int], b: list[int], features: list[np.ndarray], frames: list[Frame]) -> float:
    distances: list[float] = []
    max_h = max(frame.bbox[3] for frame in frames)
    for i in a:
        for j in b:
            hist_a = features[i][:-2]
            hist_b = features[j][:-2]
            color = 0.5 * float(np.abs(hist_a - hist_b).sum())
            height = abs(frames[i].bbox[3] - frames[j].bbox[3]) / max(1, max_h)
            aspect = abs(features[i][-1] - features[j][-1]) / 4.0
            dist = 0.7 * color + 0.2 * height + 0.1 * min(1.0, aspect)
            if frames[i].row_id == frames[j].row_id:
                dist *= 0.8
            distances.append(dist)
    return float(np.mean(distances))


def describe_entities(
    clusters: dict[str, list[Frame]],
    rgba: np.ndarray,
    debug: DebugLog | None = None,
) -> list[dict[str, Any]]:
    if debug:
        debug.section("Entity Description")
    if not clusters:
        return []
    all_areas = [frame.bbox[2] * frame.bbox[3] for frames in clusters.values() for frame in frames]
    median_area = float(np.median(all_areas)) if all_areas else 1.0
    if debug:
        debug.kv("median_frame_area", f"{median_area:.2f}")
    entities: list[dict[str, Any]] = []
    for entity_id, frames in clusters.items():
        rows = sorted({frame.row_id for frame in frames})
        avg_area = float(np.mean([frame.bbox[2] * frame.bbox[3] for frame in frames]))
        avg_h = float(np.mean([frame.bbox[3] for frame in frames]))
        entity_type = "character"
        if len(frames) <= 2 and avg_area > median_area * 4:
            entity_type = "portrait"
        elif avg_h < 18 or len(frames) <= 2:
            entity_type = "effect"
        entities.append(
            {
                "id": entity_id,
                "type": entity_type,
                "description": f"Auto-clustered {entity_type}",
                "frame_count": len(frames),
                "rows": rows,
                "frames": [frame.id for frame in frames],
            }
        )
        if debug:
            debug.add(
                f"entity: id={entity_id} type={entity_type} frame_count={len(frames)} "
                f"rows={rows} avg_area={avg_area:.2f} avg_h={avg_h:.2f}"
            )
    return entities


def write_stage_outputs(
    out_dir: Path,
    input_path: Path,
    image: Image.Image,
    rgba: np.ndarray,
    mask: np.ndarray,
    frames: list[Frame],
    entities: list[dict[str, Any]],
    warnings: list[str],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = out_dir / "debug"
    montage_dir = out_dir / "montages"
    debug_dir.mkdir(exist_ok=True)
    montage_dir.mkdir(exist_ok=True)

    Image.fromarray(mask).save(debug_dir / "foreground_mask.png")
    draw = ImageDraw.Draw(image.copy())
    boxed = image.copy()
    draw = ImageDraw.Draw(boxed)
    for frame in frames:
        x, y, w, h = frame.bbox
        draw.rectangle((x, y, x + w, y + h), outline=(255, 60, 60, 255), width=1)
        draw.text((x, max(0, y - 10)), frame.id, fill=(255, 255, 255, 255))
    boxed.save(debug_dir / "detected_frames.png")

    rows: dict[int, list[dict[str, Any]]] = {}
    for frame in frames:
        rows.setdefault(frame.row_id, []).append({"id": frame.id, "bbox": frame.bbox, "entity": frame.entity_id})
    slicer_result = {
        "source": str(input_path),
        "sheet_size": {"w": image.width, "h": image.height},
        "rows": [
            {"row_id": row_id, "frames": sorted(row_frames, key=lambda f: f["bbox"][0])}
            for row_id, row_frames in sorted(rows.items())
        ],
        "warnings": warnings,
    }
    _write_json(out_dir / "slicer_result.json", slicer_result)
    _write_json(out_dir / "characters.json", {"characters": entities, "variants": [], "warnings": warnings})

    by_entity = {entity["id"]: [f for f in frames if f.entity_id == entity["id"]] for entity in entities}
    for entity_id, entity_frames in by_entity.items():
        by_row: dict[int, list[Frame]] = {}
        for frame in entity_frames:
            by_row.setdefault(frame.row_id, []).append(frame)
        for row_id, row_frames in by_row.items():
            make_montage(image, row_frames, montage_dir / f"{entity_id}_row_{row_id:02d}.png")


def package_entities(
    out_dir: Path,
    input_path: Path,
    image: Image.Image,
    frames: list[Frame],
    entities: list[dict[str, Any]],
    debug: DebugLog | None = None,
) -> None:
    if debug:
        debug.section("Packaging")
    frame_map = {frame.id: frame for frame in frames}
    for entity in entities:
        entity_frames = [frame_map[fid] for fid in entity["frames"] if fid in frame_map]
        if not entity_frames:
            continue
        entity_dir = out_dir / entity["id"]
        frames_dir = entity_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        max_w = max(frame.bbox[2] for frame in entity_frames) + 8
        max_h = max(frame.bbox[3] for frame in entity_frames) + 8
        if debug:
            debug.add(
                f"package_entity: id={entity['id']} type={entity['type']} "
                f"frames={len(entity_frames)} frame_size={max_w}x{max_h}"
            )

        normalized: dict[str, Image.Image] = {}
        for frame in entity_frames:
            x, y, w, h = frame.bbox
            crop = image.crop((x, y, x + w, y + h))
            canvas = Image.new("RGBA", (max_w, max_h), (0, 0, 0, 0))
            paste_x = (max_w - w) // 2
            paste_y = max_h - h - 4
            canvas.alpha_composite(crop, (paste_x, paste_y))
            normalized[frame.id] = canvas
            canvas.save(frames_dir / f"{frame.id}.png")

        cols = max(1, math.ceil(math.sqrt(len(normalized))))
        rows = math.ceil(len(normalized) / cols)
        packed = Image.new("RGBA", (cols * max_w, rows * max_h), (0, 0, 0, 0))
        frame_defs: dict[str, dict[str, int]] = {}
        for index, (frame_id, frame_image) in enumerate(normalized.items()):
            px = (index % cols) * max_w
            py = (index // cols) * max_h
            packed.alpha_composite(frame_image, (px, py))
            frame_defs[frame_id] = {"x": px, "y": py, "w": max_w, "h": max_h, "offset_y": 0}
        packed.save(entity_dir / "packed.png")

        animations = build_animations(entity_frames, entity["type"], debug, entity["id"])
        atlas = {
            "meta": {
                "app": "sprite-forge",
                "version": "0.1.0",
                "source": str(input_path),
                "frame_size": {"w": max_w, "h": max_h},
                "sheet": "packed.png",
                "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
                "entity": {"id": entity["id"], "type": entity["type"]},
            },
            "frames": frame_defs,
            "animations": animations,
            "warnings": [],
        }
        _write_json(entity_dir / "atlas.json", atlas)
        _write_json(entity_dir / "statemachine.json", build_statemachine(animations))


def build_animations(
    frames: list[Frame],
    entity_type: str,
    debug: DebugLog | None = None,
    entity_id: str = "",
) -> dict[str, dict[str, Any]]:
    animations: dict[str, dict[str, Any]] = {}
    row_groups: dict[int, list[Frame]] = {}
    for frame in frames:
        row_groups.setdefault(frame.row_id, []).append(frame)
    used: dict[str, int] = {}
    character_rows = sorted(row_groups)
    for order, row_id in enumerate(character_rows):
        row = sorted(row_groups[row_id], key=lambda f: f.col_id)
        motion, fps, loop, confidence = classify_motion(row, entity_type, order)
        name = _unique_motion_name(motion, used)
        animations[name] = {
            "frames": [frame.id for frame in row],
            "fps": fps,
            "loop": loop,
            "confidence": confidence,
            "source_row": row_id,
        }
        if debug:
            widths = [frame.bbox[2] for frame in row]
            heights = [frame.bbox[3] for frame in row]
            debug.add(
                f"animation: entity={entity_id} row={row_id} name={name} motion={motion} "
                f"frames={[frame.id for frame in row]} fps={fps} loop={loop} confidence={confidence:.2f} "
                f"widths={widths} heights={heights}"
            )
    return animations


def classify_motion(row: list[Frame], entity_type: str, order: int) -> tuple[str, int, bool, float]:
    if entity_type in {"effect", "prop"}:
        return "special", 12, False, 0.55
    if entity_type == "portrait":
        return "idle", 1, True, 0.5
    widths = np.array([frame.bbox[2] for frame in row], dtype=np.float32)
    heights = np.array([frame.bbox[3] for frame in row], dtype=np.float32)
    avg_aspect = float(np.mean(widths / np.maximum(1, heights)))
    height_var = float(np.std(heights) / max(1.0, np.mean(heights)))
    count = len(row)
    if count == 1:
        return "idle", 6, True, 0.6
    if avg_aspect > 1.45:
        return ("down" if count <= 2 else "knockdown"), 8, count <= 2, 0.68
    if order == 0:
        return "idle", 7, True, 0.62
    if count >= 4 and height_var < 0.18:
        return "walk", 10, True, 0.58
    if count <= 3 and avg_aspect < 0.9:
        return "jump", 10, False, 0.52
    cycle = ["punch", "kick", "hit", "getup", "victory", "special"]
    motion = cycle[(order - 1) % len(cycle)]
    return motion, 12 if motion in {"punch", "kick", "special"} else 9, motion == "victory", 0.5


def build_statemachine(animations: dict[str, dict[str, Any]]) -> dict[str, Any]:
    initial = "idle" if "idle" in animations else next(iter(animations), "idle")
    rules: list[dict[str, Any]] = [
        {"from": "*", "on": "hit_received", "to": "hit", "interrupt": True},
        {"from": "hit", "on": "anim_end", "to": initial},
        {"from": "knockdown", "on": "anim_end", "to": "down" if "down" in animations else initial},
        {"from": "down", "on": "timer:1000ms", "to": "getup" if "getup" in animations else initial},
        {"from": "getup", "on": "anim_end", "to": initial},
    ]
    for name, anim in animations.items():
        if not anim.get("loop") and name not in {"hit", "knockdown", "getup"}:
            rules.append({"from": name, "on": "anim_end", "to": initial})
    return {"initial": initial, "rules": rules}


def _unique_motion_name(motion: str, used: dict[str, int]) -> str:
    used[motion] = used.get(motion, 0) + 1
    if used[motion] == 1:
        return motion
    return f"{motion}_{used[motion]}"


def make_montage(image: Image.Image, frames: list[Frame], out_path: Path) -> None:
    frames = sorted(frames, key=lambda f: (f.row_id, f.col_id))
    if not frames:
        return
    crops = [image.crop((f.bbox[0], f.bbox[1], f.bbox[0] + f.bbox[2], f.bbox[1] + f.bbox[3])) for f in frames]
    cell_w = max(c.width for c in crops) + 8
    cell_h = max(c.height for c in crops) + 28
    montage = Image.new("RGBA", (cell_w * len(crops), cell_h), (24, 24, 28, 255))
    draw = ImageDraw.Draw(montage)
    font = ImageFont.load_default()
    for index, crop in enumerate(crops):
        x = index * cell_w + (cell_w - crop.width) // 2
        y = cell_h - crop.height - 4
        montage.alpha_composite(crop, (x, y))
        label = str(index)
        draw.rectangle((index * cell_w + 2, 2, index * cell_w + 22, 18), fill=(0, 0, 0, 220))
        draw.text((index * cell_w + 7, 5), label, fill=(255, 255, 255, 255), font=font)
    montage.save(out_path)


def write_preview(out_dir: Path, input_path: Path, entities: list[dict[str, Any]]) -> None:
    manifests: list[dict[str, Any]] = []
    for entity in entities:
        atlas_path = out_dir / entity["id"] / "atlas.json"
        if atlas_path.exists():
            atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
            manifests.append(
                {
                    "id": entity["id"],
                    "type": entity["type"],
                    "description": entity["description"],
                    "frameCount": entity["frame_count"],
                    "atlas": f"{entity['id']}/atlas.json",
                    "image": f"{entity['id']}/packed.png",
                    "animations": atlas["animations"],
                    "frameSize": atlas["meta"]["frame_size"],
                }
            )
    data = json.dumps({"source": input_path.name, "entities": manifests}, ensure_ascii=False)
    html = PREVIEW_HTML.replace("__SPRITE_DATA__", data)
    (out_dir / "preview.html").write_text(html, encoding="utf-8")


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-").lower()
    return slug or "sheet"


def _ensure_clean_output(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


PREVIEW_HTML = r"""<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SpriteForge Preview</title>
  <style>
    :root { color-scheme: dark; font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    body { margin: 0; background: #16181d; color: #f4f1e8; }
    header { position: sticky; top: 0; z-index: 2; display: flex; gap: 18px; align-items: center; padding: 12px 18px; background: #20242b; border-bottom: 1px solid #3b414a; }
    h1 { font-size: 18px; margin: 0; font-weight: 700; }
    main { padding: 18px; }
    .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .controls button, select { background: #313743; color: #fff; border: 1px solid #596170; border-radius: 6px; padding: 8px 10px; }
    input[type="range"] { width: 180px; }
    section { margin: 0 0 28px; }
    h2 { font-size: 16px; font-weight: 700; margin: 0 0 10px; color: #ffe08a; }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(172px, 1fr)); gap: 12px; }
    .card { border: 1px solid #3a404a; border-radius: 8px; background: #20242b; padding: 10px; }
    .card.review { border-color: #d7af37; }
    canvas { width: 100%; height: 132px; image-rendering: pixelated; background: #101216; border-radius: 6px; }
    .meta { display: flex; justify-content: space-between; gap: 8px; margin-top: 8px; font-size: 12px; color: #c8d0dc; }
    .name { color: #fff; font-weight: 700; overflow-wrap: anywhere; }
  </style>
</head>
<body>
  <header>
    <h1>SpriteForge Preview</h1>
    <div class="controls">
      <label>Speed <input id="speed" type="range" min="0.25" max="2" value="1" step="0.05"></label>
      <button id="step">Step</button>
      <button id="pause">Pause</button>
      <select id="entityFilter"><option value="">All entities</option></select>
    </div>
  </header>
  <main id="app"></main>
  <script>
    const DATA = __SPRITE_DATA__;
    const app = document.getElementById("app");
    const speed = document.getElementById("speed");
    const step = document.getElementById("step");
    const pause = document.getElementById("pause");
    const filter = document.getElementById("entityFilter");
    let paused = false;
    let forceStep = 0;
    const players = [];

    for (const entity of DATA.entities) {
      const option = document.createElement("option");
      option.value = entity.id;
      option.textContent = `${entity.id} (${entity.type})`;
      filter.appendChild(option);
      const section = document.createElement("section");
      section.dataset.entity = entity.id;
      section.innerHTML = `<h2>${entity.id} · ${entity.type} · ${entity.frameCount} frames</h2><div class="grid"></div>`;
      app.appendChild(section);
      const grid = section.querySelector(".grid");
      const image = new Image();
      image.src = entity.image;
      for (const [name, anim] of Object.entries(entity.animations)) {
        const card = document.createElement("article");
        card.className = `card ${anim.confidence < 0.7 ? "review" : ""}`;
        card.innerHTML = `<canvas width="160" height="132"></canvas><div class="meta"><span class="name">${name}</span><span>${anim.fps}fps ${anim.loop ? "loop" : "once"}</span></div><div class="meta"><span>row ${anim.source_row}</span><span>confidence ${Number(anim.confidence).toFixed(2)}</span></div>`;
        grid.appendChild(card);
        players.push({ entity, image, anim, name, canvas: card.querySelector("canvas"), time: 0, index: 0 });
      }
    }

    filter.addEventListener("change", () => {
      document.querySelectorAll("section").forEach(section => {
        section.style.display = !filter.value || section.dataset.entity === filter.value ? "" : "none";
      });
    });
    step.addEventListener("click", () => { forceStep++; });
    pause.addEventListener("click", () => {
      paused = !paused;
      pause.textContent = paused ? "Play" : "Pause";
    });

    let last = performance.now();
    requestAnimationFrame(tick);
    function tick(now) {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      for (const player of players) drawPlayer(player, dt);
      forceStep = 0;
      requestAnimationFrame(tick);
    }

    function drawPlayer(player, dt) {
      const ctx = player.canvas.getContext("2d");
      const frames = player.anim.frames;
      if (!frames.length) return;
      if (!paused) {
        player.time += dt * Number(speed.value);
        const frameDuration = 1 / Math.max(1, player.anim.fps);
        while (player.time >= frameDuration) {
          player.time -= frameDuration;
          player.index++;
          if (player.index >= frames.length) player.index = player.anim.loop ? 0 : frames.length - 1;
        }
      }
      if (forceStep) player.index = (player.index + forceStep) % frames.length;
      const frameId = frames[player.index];
      const frame = player.entity.frameSize;
      const defs = player.entity._defs || {};
      if (!player.entity._defsLoaded) {
        fetch(player.entity.atlas).then(r => r.json()).then(a => { player.entity._defs = a.frames; player.entity._defsLoaded = true; });
      }
      const def = defs[frameId] || { x: 0, y: 0, w: frame.w, h: frame.h };
      ctx.clearRect(0, 0, player.canvas.width, player.canvas.height);
      const scale = Math.min(player.canvas.width / def.w, player.canvas.height / def.h) * 0.9;
      const dw = def.w * scale;
      const dh = def.h * scale;
      const dx = (player.canvas.width - dw) / 2;
      const dy = player.canvas.height - dh - 8;
      if (player.image.complete && def) ctx.drawImage(player.image, def.x, def.y, def.w, def.h, dx, dy, dw, dh);
    }
  </script>
</body>
</html>
"""
