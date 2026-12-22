import argparse
import json
import math
import os
from pathlib import Path
import cv2
import numpy as np

"""
Shared drawing, cropping, and training-dictionary steps for keypoint annotations.

Both the Keymakr and CVAT scripts turn their own files into this record shape,
then call annotate_records:

{
  "keypoint_order": ["pt_name_1", "pt_name_2", ...],
  "images": [
    {
      "file": "image.jpg",
      "width": 960,
      "height": 540,
      "targets": [
        {
          "class": "SomeClass",
          "class_id": 0,
          "bbox": {"x1": 1, "y1": 2, "x2": 3, "y2": 4},
          "keypoints": {"pt_name_1": [x, y, visibility]}
        }
      ]
    }
  ]
}

A keypoint visibility of 0 means the point was not labeled. Those points are skipped.

filename.jpg with three boxes becomes filename_1.jpg, filename_2.jpg, and
filename_3.jpg. Other objects are filled black in each image. annotations/ holds
those images, a JSON file per image, and cropped_annotations.json. overlays/
holds a full-size drawing of each one, with the legend at the top left. Without
crop_save the image stays full frame. With crop_save it is cropped around its
box and that crop is centered on the overlay so the legend does not cover it.
"""

BBOX_COLOR = (0, 220, 0)
LABEL_BG = (0, 0, 0)
LABEL_FG = (255, 255, 255)
LEGEND_BG = (20, 20, 20)
OBJECT_MASK_COLOR = (0, 0, 0)
CROPPED_ANNOTATION_NAME = "cropped_annotations.json"
ANNOTATION_DICT_NAME = "annotations_dict.json"
IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
# BGR colors, one per keypoint name, cycled when an annotation has more names.
KEYPOINT_PALETTE = [
    (60, 76, 231),
    (24, 126, 250),
    (40, 214, 255),
    (80, 175, 76),
    (219, 152, 52),
    (182, 89, 155),
    (113, 204, 46),
    (180, 180, 40),
    (255, 255, 255),
    (90, 90, 255),
]

def index_images(image_folder: Path, excludes: list[Path] | None = None) -> dict[str, Path]:
    """Map lowercase file names to image paths, preferring the shallowest match."""
    excluded = {path.resolve() for path in excludes or []}
    matches: dict[str, list[Path]] = {}
    for root, directories, filenames in os.walk(image_folder):
        current = Path(root).resolve()
        if any(current == folder or folder in current.parents for folder in excluded):
            directories.clear()
            continue
        directories[:] = [
            directory
            for directory in directories
            if (current / directory).resolve() not in excluded
        ]
        for filename in filenames:
            matches.setdefault(filename.casefold(), []).append(current / filename)

    index = {}
    for key, paths in matches.items():
        paths.sort(key=lambda path: (len(path.relative_to(image_folder).parts), path.as_posix()))
        index[key] = paths[0]
        if len(paths) > 1:
            extras = ", ".join(str(path) for path in paths[1:])
            print(f"Multiple images named {paths[0].name}; using {paths[0]} (also found {extras})")
    return index


def resolve_image(image_folder: Path, file_name: str, index: dict[str, Path]) -> Path | None:
    """
    Return the path to an image file, either directly or from the index.
    """
    direct = image_folder / file_name
    if direct.is_file():
        return direct
    return index.get(Path(file_name).name.casefold())


def _draw_scale(image) -> float:
    """
    Scale for drawing boxes and keypoints, based on the longest side of the image.
    """
    longest = max(image.shape[0], image.shape[1])
    return max(longest / 1000.0, 0.6)


def _put_label(image, text: str, origin: tuple[int, int], font_scale: float, thickness: int) -> None:
    """
    Put a label on the image the given origin and with the font and thickness.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    x = max(0, min(x, image.shape[1] - 1))
    y = max(height + 2, min(y, image.shape[0] - 1))
    cv2.rectangle(
        image,
        (x, y - height - 4),
        (min(image.shape[1] - 1, x + width + 6), min(image.shape[0] - 1, y + baseline)),
        LABEL_BG,
        -1,
    )
    cv2.putText(image, text, (x + 2, y), font, font_scale, LABEL_FG, thickness, cv2.LINE_AA)


def _visible_point(point) -> tuple[float, float] | None:
    """
    Return the x, y coordinates of a point if it is visible, otherwise None.
    """
    if not isinstance(point, (list, tuple)) or len(point) < 2:
        return None
    if len(point) >= 3 and float(point[2]) <= 0:
        return None
    return float(point[0]), float(point[1])


def _keypoint_names(targets: list, keypoint_order: list[str]) -> list[str]:
    """
    Return a list of keypoint names, starting with the order list and then any other names in the targets.
    """
    names = [name for name in keypoint_order if isinstance(name, str)]
    seen = set(names)
    for target in targets:
        keypoints = target.get("keypoints") or {}
        if not isinstance(keypoints, dict):
            continue
        for name in keypoints:
            if name not in seen:
                names.append(name)
                seen.add(name)
    return names


def _keypoint_colors(targets: list, keypoint_order: list[str]) -> tuple[list[str], dict[str, tuple[int, int, int]]]:
    """
    Random colors for the keypoints, one per name in the order list, then any other names in the targets.
    """
    names = _keypoint_names(targets, keypoint_order)
    colors = {
        name: KEYPOINT_PALETTE[index % len(KEYPOINT_PALETTE)]
        for index, name in enumerate(names)
    }
    return names, colors


def _rotate_point(x: float, y: float, angle_deg: float, cx: float, cy: float) -> tuple[float, float]:
    """Rotate a point around a center. The angle matches CVAT's box rotation."""
    radians = math.radians(angle_deg)
    cosine = math.cos(radians)
    sine = math.sin(radians)
    dx = x - cx
    dy = y - cy
    return cx + dx * cosine - dy * sine, cy + dx * sine + dy * cosine


def bbox_corners(bbox: dict) -> list[tuple[float, float]] | None:
    """
    Four corners of a box. A rotation value turns the stored rectangle around its center.
    """
    try:
        x1 = float(bbox["x1"])
        y1 = float(bbox["y1"])
        x2 = float(bbox["x2"])
        y2 = float(bbox["y2"])
        rotation = float(bbox.get("rotation") or 0)
    except (KeyError, TypeError, ValueError):
        return None
    corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    if rotation:
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        corners = [_rotate_point(x, y, rotation, cx, cy) for x, y in corners]
    return corners


def draw_targets(image, 
                 targets: list,
                 keypoint_order: list[str],
                 include_legend: bool = True,
                 # Use the defaults for these for now
                 min_thickness: int = 1,
                 thickness_mult: int = 2,
                 min_font: float = 0.4,
                 font_mult: float = 0.45,
                 min_radius: int = 3,
                 radius_mult: int = 4) -> tuple:
    """
    Draw boxes and visible keypoints. Returns the image and how many points were drawn.
    """
    annotated = image.copy()
    scale = _draw_scale(annotated)
    thickness = max(min_thickness, int(round(thickness_mult * scale)))
    font_scale = max(min_font, font_mult * scale)
    radius = max(min_radius, int(round(radius_mult * scale)))
    names, colors = _keypoint_colors(targets, keypoint_order)
    points_drawn = 0
    boxes = []

    for target in targets:
        bbox = target.get("bbox") or {}
        corners = bbox_corners(bbox)
        if corners:
            xs = [point[0] for point in corners]
            ys = [point[1] for point in corners]
            boxes.append((
                int(round(min(xs))),
                int(round(min(ys))),
                int(round(max(xs))),
                int(round(max(ys))),
            ))
            try:
                rotation = float(bbox.get("rotation") or 0)
            except (TypeError, ValueError):
                rotation = 0
            if rotation:
                polygon = np.array(
                    [[int(round(x)), int(round(y))] for x, y in corners],
                    dtype=np.int32,
                )
                cv2.polylines(annotated, [polygon], True, BBOX_COLOR, thickness, cv2.LINE_AA)
                label_x, label_y = min(corners, key=lambda point: (point[1], point[0]))
            else:
                x1 = int(round(float(bbox["x1"])))
                y1 = int(round(float(bbox["y1"])))
                x2 = int(round(float(bbox["x2"])))
                y2 = int(round(float(bbox["y2"])))
                cv2.rectangle(annotated, (x1, y1), (x2, y2), BBOX_COLOR, thickness, cv2.LINE_AA)
                label_x, label_y = x1, y1
            label = str(target.get("class") or "")
            if label:
                _put_label(
                    annotated,
                    label,
                    (int(round(label_x)), int(round(label_y)) - 4),
                    font_scale,
                    max(1, thickness - 1),
                )

        keypoints = target.get("keypoints") or {}
        if not isinstance(keypoints, dict):
            continue
        ordered = [name for name in names if name in keypoints]
        ordered.extend(name for name in keypoints if name not in colors)
        for name in ordered:
            point = _visible_point(keypoints.get(name))
            if point is None:
                continue
            center = (int(round(point[0])), int(round(point[1])))
            color = colors.get(name, KEYPOINT_PALETTE[0])
            cv2.circle(annotated, center, radius, color, 1, cv2.LINE_AA)
            x, y = center
            if 0 <= y < annotated.shape[0] and 0 <= x < annotated.shape[1]:
                annotated[y, x] = color
            points_drawn += 1

    if include_legend:
        _draw_legend(annotated, names, colors, font_scale, thickness, boxes)
    return annotated, points_drawn


def _legend_origin(image, legend_w: int, legend_h: int, boxes: list[tuple[int, int, int, int]],
                   start_x: int = 8, start_y: int = 8, margin: int=8) -> tuple[int, int]:
    """
    Find a corner of the image where the legend can be drawn without overlapping any boxes.
    """
    height, width = image.shape[:2]
    # Try the four corners, with a small margin, and pick the first one that does not overlap any boxes.
    candidates = [
        (start_x, start_y),
        (max(start_x, width - legend_w - margin), start_y),
        (start_x, max(start_y, height - legend_h - margin)),
        (max(start_x, width - legend_w - margin), max(start_y, height - legend_h - margin)),
    ]

    def overlaps(x: int, y: int) -> bool:
        right, bottom = x + legend_w, y + legend_h
        return any(x < x2 and right > x1 and y < y2 and bottom > y1 for x1, y1, x2, y2 in boxes)

    for origin in candidates:
        if not overlaps(*origin):
            return origin
    return candidates[0]


def _draw_legend(image, names: list[str], colors: dict[str, tuple[int, int, int]], font_scale: float, thickness: int, boxes: list[tuple[int, int, int, int]]) -> None:
    """
    Draw a legends for the keypoints on the image. For example: if the keypoints are [top, bottom, down], it draws the lables and colored circles next to it
    on the top left corner by default. This is done to not clutter an image with keypoints and lables that may be close together.
    """
    if not names:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    line_height = max(16, int(round(18 * font_scale / 0.45)))
    swatch = max(8, line_height // 2)
    text_sizes = [cv2.getTextSize(name, font, font_scale, max(1, thickness - 1))[0] for name in names]
    width = swatch + 10 + (max(size[0] for size in text_sizes) if text_sizes else 0) + 8
    height = 8 + line_height * len(names)
    x0, y0 = _legend_origin(image, width, height, boxes)
    x1 = min(image.shape[1] - 1, x0 + width)
    y1 = min(image.shape[0] - 1, y0 + height)
    cv2.rectangle(image, (x0, y0), (x1, y1), LEGEND_BG, -1)
    for index, name in enumerate(names):
        cy = y0 + 6 + index * line_height + swatch // 2
        cx = x0 + 6 + swatch // 2
        cv2.circle(image, (cx, cy), max(3, swatch // 2), colors[name], -1, cv2.LINE_AA)
        cv2.putText(
            image,
            name,
            (x0 + swatch + 12, cy + swatch // 3),
            font,
            font_scale,
            LABEL_FG,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

def crop_bounds(bbox: dict, padding: int, width: int, height: int) -> tuple[int, int, int, int] | None:
    """
    Inclusive pixel bounds of a box plus padding, clipped to the image.
    """
    corners = bbox_corners(bbox)
    if not corners:
        return None
    xs = [point[0] for point in corners]
    ys = [point[1] for point in corners]
    left = max(0, math.floor(min(xs)) - padding)
    top = max(0, math.floor(min(ys)) - padding)
    right = min(width, math.floor(max(xs)) + 1 + padding)
    bottom = min(height, math.floor(max(ys)) + 1 + padding)
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def translate_keypoints(keypoints: dict, origin_x: int, origin_y: int, visibility_for_output=None) -> dict:
    """
    Shift keypoints into a crop. Unlabeled points stay at [0, 0, 0].
    visibility_for_output, when given, maps the source visibility to the value that is written.
    """
    translated = {}
    if not isinstance(keypoints, dict):
        return translated
    for name, point in keypoints.items():
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            translated[name] = [0, 0, 0]
            continue
        try:
            visibility = float(point[2]) if len(point) >= 3 else 1.0
            x = float(point[0])
            y = float(point[1])
        except (TypeError, ValueError):
            translated[name] = [0, 0, 0]
            continue
        if visibility <= 0:
            translated[name] = [0, 0, 0]
            continue
        shifted_x = round(x - origin_x, 2)
        shifted_y = round(y - origin_y, 2)
        if visibility_for_output is None:
            visibility_out = int(visibility) if visibility.is_integer() else visibility
        else:
            visibility_out = visibility_for_output(visibility)
        translated[name] = [shifted_x, shifted_y, visibility_out]
    return translated


def place_annotated_crop(image, annotated_crop,
                         targets: list,
                         keypoint_order: list[str],
                         legend_on_top: bool = False,
                         # Use the defaults for these for now
                         min_thickness: int = 1,
                         thickness_mult: int = 2,
                         min_font: float = 0.4,
                         font_mult: float = 0.45) -> any:
    """
    Full-size canvas with a top-left legend and the annotated image centered on it.
    This is done to avoid the legend covering the annotated object, which makes it unreadable.
    """
    canvas = image.copy()
    canvas[:] = 0
    scale = _draw_scale(canvas)
    thickness = max(min_thickness, int(round(thickness_mult * scale)))
    font_scale = max(min_font, font_mult * scale)
    names, colors = _keypoint_colors(targets, keypoint_order)

    def draw_legend() -> None:
        _draw_legend(canvas, names, colors, font_scale, thickness, [])

    if not legend_on_top:
        draw_legend()
    crop_height, crop_width = annotated_crop.shape[:2]
    y0 = max(0, (canvas.shape[0] - crop_height) // 2)
    x0 = max(0, (canvas.shape[1] - crop_width) // 2)
    y1 = min(canvas.shape[0], y0 + crop_height)
    x1 = min(canvas.shape[1], x0 + crop_width)
    canvas[y0:y1, x0:x1] = annotated_crop[: y1 - y0, : x1 - x0]
    if legend_on_top:
        draw_legend()
    return canvas


def mask_other_objects(image, targets: list, keep_index: int):
    """Fill every other object's box with black, then restore the kept object.
    This is done to not introduce the similar target in the crop without any labeling, 
    which may confuse ML training."""
    masked = image.copy()
    height, width = masked.shape[:2]
    for index, other in enumerate(targets):
        if index == keep_index:
            continue
        bounds = crop_bounds(other.get("bbox") or {}, 0, width, height)
        if bounds is None:
            continue
        left, top, right, bottom = bounds
        masked[top:bottom, left:right] = OBJECT_MASK_COLOR
    kept = crop_bounds(targets[keep_index].get("bbox") or {}, 0, width, height)
    if kept is not None:
        left, top, right, bottom = kept
        masked[top:bottom, left:right] = image[top:bottom, left:right]
    return masked


def _target_record(target: dict, origin_x: int, origin_y: int, visibility_for_output=None) -> dict:
    """Convert a target to a record for saving, translating the box and keypoints into the cropped image."""
    bbox = target["bbox"]
    record_target = {"class": target.get("class")}
    if "class_id" in target:
        record_target["class_id"] = target["class_id"]
    record_target["bbox"] = {
        "x1": round(float(bbox["x1"]) - origin_x, 2),
        "y1": round(float(bbox["y1"]) - origin_y, 2),
        "x2": round(float(bbox["x2"]) - origin_x, 2),
        "y2": round(float(bbox["y2"]) - origin_y, 2),
    }
    if bbox.get("rotation"):
        record_target["bbox"]["rotation"] = bbox["rotation"]
    record_target["keypoints"] = translate_keypoints(
        target.get("keypoints") or {}, origin_x, origin_y, visibility_for_output
    )
    return record_target


def save_target_images(
    image,
    file_name: str,
    targets: list,
    annotations_dir: Path,
    overlays_dir: Path,
    padding: int,
    keypoint_order: list[str],
    crop_save: bool,
    visibility_for_output=None,
) -> list[dict]:
    """
    Save one masked image per target, plus a full-size overlay.
    Returns a list of records for each saved image.
    """
    records = []
    stem = Path(file_name).stem
    suffix = Path(file_name).suffix or ".jpg"
    height, width = image.shape[:2]
    image_index = 0
    for keep_index, target in enumerate(targets):
        if target.get("bbox") is None or crop_bounds(target.get("bbox") or {}, 0, width, height) is None:
            print(f"Skipping a target in {file_name} with no bounding box")
            continue
        masked = mask_other_objects(image, targets, keep_index)
        if crop_save:
            left, top, right, bottom = crop_bounds(target["bbox"], padding, width, height)
            saved = masked[top:bottom, left:right]
            origin_x, origin_y = left, top
            applied_padding = padding
        else:
            saved = masked
            origin_x = origin_y = 0
            applied_padding = 0
        if saved.size == 0:
            print(f"Skipping an empty image in {file_name}")
            continue
        image_index += 1
        image_name = f"{stem}_{image_index}{suffix}"
        record_target = _target_record(target, origin_x, origin_y, visibility_for_output)
        record = {
            "file": image_name,
            "source_file": Path(file_name).name,
            "width": int(saved.shape[1]),
            "height": int(saved.shape[0]),
            "targets": [record_target],
        }
        annotation_path = annotations_dir / image_name
        if not cv2.imwrite(str(annotation_path), saved):
            print(f"Could not write {annotation_path}")
            continue
        sidecar = {
            "file": image_name,
            "source_file": record["source_file"],
            "width": record["width"],
            "height": record["height"],
            "padding": applied_padding,
            "keypoint_order": keypoint_order,
            "targets": [record_target],
        }
        sidecar_path = annotations_dir / f"{stem}_{image_index}.json"
        sidecar_path.write_text(json.dumps(sidecar, indent=2) + "\n")
        annotated_view, _points_drawn = draw_targets(
            saved, [record_target], keypoint_order, include_legend=False
        )
        overlay = place_annotated_crop(
            image,
            annotated_view,
            [record_target],
            keypoint_order,
            legend_on_top=not crop_save,
        )
        overlay_path = overlays_dir / image_name
        if not cv2.imwrite(str(overlay_path), overlay):
            print(f"Could not write {overlay_path}")
            continue
        print(f"{file_name} overlay {image_index} -> {overlay_path}")
        records.append(record)
        print(f"{file_name} image {image_index} -> {annotation_path}")
    return records


def write_crop_annotation(destination: Path, payload: dict, keypoint_order: list[str], padding: int, records: list[dict]) -> Path:
    """
    Writes a single JSON document with the cropped images and their targets.
    """
    document = {}
    if "project" in payload:
        document["project"] = payload["project"]
    if "class_mapping" in payload:
        document["class_mapping"] = payload["class_mapping"]
    document["keypoint_order"] = keypoint_order
    document["padding"] = padding
    document["images"] = records
    path = destination / CROPPED_ANNOTATION_NAME
    path.write_text(json.dumps(document, indent=2) + "\n")
    return path


def annotate_records(
    image_folder: Path,
    payload: dict,
    output_folder: Path | None,
    draw: bool,
    crop_save: bool = False,
    padding: int = 0,
    visibility_for_output=None,
) -> int:
    """
    Write one masked image per target in a normalized annotation payload.
    If draw is True, the images are saved under annotations/ and overlays/.
    If crop_save is True, each image is cropped around its box.
    If padding is greater than 0, that many pixels are added on each side of a crop.
    Returns the number of images written.
    """
    if not image_folder.is_dir():
        raise NotADirectoryError(f"Image folder does not exist: {image_folder}")
    if not isinstance(payload, dict) or not isinstance(payload.get("images"), list):
        raise ValueError("Annotation payload must be an object with an 'images' list")
    order = payload.get("keypoint_order") or []
    if not isinstance(order, list):
        raise ValueError("'keypoint_order' must be a list")

    images = payload["images"]
    keypoint_order = [name for name in payload.get("keypoint_order") or [] if isinstance(name, str)]
    base = output_folder if output_folder is not None else image_folder
    annotations_dir = base / "annotations"
    overlays_dir = base / "overlays"
    destination = base
    output_dirs = [annotations_dir, overlays_dir]
    index = index_images(image_folder.resolve(), output_dirs)

    if draw or crop_save:
        for folder in output_dirs:
            folder.mkdir(parents=True, exist_ok=True)

    missing = 0
    boxes = 0
    crop_records = []
    for entry in images:
        file_name = entry.get("file") if isinstance(entry, dict) else None
        if not file_name:
            print("Skipping an image entry with no file name")
            missing += 1
            continue
        source = resolve_image(image_folder, file_name, index)
        targets = entry.get("targets") or []
        boxes += len(targets)
        if source is None:
            print(f"No image found for {file_name}")
            missing += 1
            continue
        if not draw and not crop_save:
            print(f"{file_name} targets={len(targets)}")
            continue

        image = cv2.imread(str(source))
        if image is None:
            print(f"Could not read {source}")
            missing += 1
            continue
        if draw or crop_save:
            crop_records.extend(
                save_target_images(
                    image,
                    file_name,
                    targets,
                    annotations_dir,
                    overlays_dir,
                    padding,
                    keypoint_order,
                    crop_save,
                    visibility_for_output,
                )
            )

    written = len(crop_records) if draw or crop_save else 0
    print(
        f"Images in annotation: {len(images)}. "
        f"Boxes: {boxes}. Written: {written}. Missing or failed: {missing}."
    )
    if draw or crop_save:
        print(f"Output folder: {destination}")
        crop_json = write_crop_annotation(
            annotations_dir, payload, keypoint_order, padding if crop_save else 0, crop_records
        )
        print(f"Images written: {written}. Keypoints: {crop_json}")
    else:
        print("Drawing is off. No images were written.")
    return written


def flatten_keypoints(keypoints: dict, keypoint_order: list[str]) -> list:
    """
    Lay keypoints out as x, y, visibility in keypoint_order.
    """
    names = [name for name in keypoint_order if isinstance(name, str)]
    seen = set(names)
    if isinstance(keypoints, dict):
        for name in keypoints:
            if name not in seen:
                names.append(name)
                seen.add(name)
    flat = []
    for name in names:
        point = keypoints.get(name) if isinstance(keypoints, dict) else None
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            flat.extend([0, 0, 0])
            continue
        visibility = point[2] if len(point) >= 3 else 0
        flat.extend([point[0], point[1], visibility])
    return flat


def create_annotation_dict(annotations_folder: Path) -> dict:
    """
    Map each image file to a flat keypoint list and class id.
    The annotations folder must contain images and matching JSON files.
    Each JSON file must have a single target with a bounding box and keypoints.
    """
    if not annotations_folder.is_dir():
        raise NotADirectoryError(f"Annotations folder does not exist: {annotations_folder}")
    mapping = {}
    image_names = sorted(
        path.name
        for path in annotations_folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    for image_name in image_names:
        sidecar_path = annotations_folder / f"{Path(image_name).stem}.json"
        if not sidecar_path.is_file():
            print(f"No annotation for {image_name}")
            continue
        with sidecar_path.open() as handle:
            payload = json.load(handle)
        targets = payload.get("targets") if isinstance(payload, dict) else None
        if not targets:
            print(f"No targets in {sidecar_path.name}")
            continue
        target = targets[0]
        if len(targets) > 1:
            print(f"{sidecar_path.name} has {len(targets)} targets; using the first")
        order = payload.get("keypoint_order") or []
        mapping[image_name] = {
            "keypoints": flatten_keypoints(target.get("keypoints") or {}, order),
            "class_id": target.get("class_id", 0),
        }
    return mapping


def write_annotation_dict(annotations_folder: Path) -> dict:
    """Write annotations_dict.json and print it. Returns the mapping."""
    mapping = create_annotation_dict(annotations_folder)
    output_path = annotations_folder / ANNOTATION_DICT_NAME
    output_path.write_text(json.dumps(mapping, indent=2) + "\n")
    print(json.dumps(mapping, indent=2))
    print(f"Wrote {len(mapping)} image(s) to {output_path}")
    return mapping


def parse_annotation_args(
    argv: list[str] | None,
    description: str,
    annotation_help: str,
    allow_rootfolder: bool = False,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    if allow_rootfolder:
        parser.add_argument(
            "--rootfolder",
            type=Path,
            default=None,
            help=(
                "Folder with annotations/ and images/. Every XML file in annotations/ "
                "is combined. Results are written under output/ in this folder unless "
                "--outputfolder is set."
            ),
        )
    parser.add_argument(
        "--imagefolder",
        type=Path,
        default=None,
        help="Folder of images named in the annotation file",
    )
    parser.add_argument(
        "--annotationfile",
        type=Path,
        default=None,
        help=annotation_help,
    )
    parser.add_argument(
        "--createannodict",
        action="store_true",
        help="Build a keypoint dictionary from an annotations folder.",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="Folder of images and matching JSON files for --createannodict.",
    )
    parser.add_argument(
        "--outputfolder",
        type=Path,
        default=None,
        help=(
            "Parent folder for annotations/ and overlays/ (default: the image folder)."
        ),
    )
    parser.add_argument(
        "--draw",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Write one masked image per object under annotations/ (default: true). "
            "Pass --no-draw to only report matches. Ignored for file output when --cropsave is set."
        ),
    )
    parser.add_argument(
        "--cropsave",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Crop each object before saving it, and center that crop on the overlay "
            "(default: false)."
        ),
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=0,
        help="Pixels of context added on each side of a crop (default: 0).",
    )
    args = parser.parse_args(argv)
    if args.padding < 0:
        parser.error("--padding must be 0 or greater")
    if args.createannodict:
        if args.annotations is None:
            parser.error("--annotations is required with --createannodict")
        return args
    rootfolder = getattr(args, "rootfolder", None)
    if rootfolder is not None:
        if args.imagefolder is not None or args.annotationfile is not None:
            parser.error("--rootfolder replaces --imagefolder and --annotationfile")
        return args
    if args.imagefolder is None or args.annotationfile is None:
        parser.error("--imagefolder and --annotationfile are required")
    return args


