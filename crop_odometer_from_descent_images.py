from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def order_quad_points(points: np.ndarray) -> np.ndarray:
    # Return points as: top-left, top-right, bottom-right, bottom-left.
    box_sum = points.sum(axis=1)
    box_diff = np.diff(points, axis=1).reshape(-1)

    top_left = points[np.argmin(box_sum)]
    bottom_right = points[np.argmax(box_sum)]
    top_right = points[np.argmin(box_diff)]
    bottom_left = points[np.argmax(box_diff)]

    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def extract_rotated_crop(image: np.ndarray, cx: float, cy: float, w: float, h: float, angle_rad: float) -> np.ndarray | None:
    width_i = int(round(w))
    height_i = int(round(h))

    if width_i < 2 or height_i < 2:
        return None

    angle_deg = float(np.degrees(angle_rad))
    rect = ((float(cx), float(cy)), (float(w), float(h)), angle_deg)
    src = order_quad_points(cv2.boxPoints(rect).astype(np.float32))

    dst = np.array(
        [
            [0, 0],
            [width_i - 1, 0],
            [width_i - 1, height_i - 1],
            [0, height_i - 1],
        ],
        dtype=np.float32,
    )

    transform = cv2.getPerspectiveTransform(src, dst)
    crop = cv2.warpPerspective(image, transform, (width_i, height_i))
    if crop.size == 0:
        return None
    return crop


def main() -> None:
    root = Path(__file__).resolve().parent
    input_dir = root / "good images"
    output_dir = root / "crops"
    model_path = root / "odometer-detection-v01.pt"

    output_dir.mkdir(parents=True, exist_ok=True)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    image_paths = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in image_extensions
    )

    if not image_paths:
        print(f"No images found in: {input_dir}")
        return

    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        return

    model = YOLO(str(model_path))

    total_crops = 0
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skipping unreadable image: {image_path.name}")
            continue

        results = model.predict(
            source=str(image_path),
            conf=0.25,
            iou=0.45,
            imgsz=640,
            verbose=False,
        )

        if not results:
            print(f"No result for: {image_path.name}")
            continue

        result = results[0]
        if result.obb is None or result.obb.xywhr is None or len(result.obb.xywhr) == 0:
            print(f"No odometer detected: {image_path.name}")
            continue

        xywhr_tensor = result.obb.xywhr
        cls_tensor = result.obb.cls if result.obb.cls is not None else None

        crop_index = 0
        for det_idx in range(len(xywhr_tensor)):
            if cls_tensor is not None and int(cls_tensor[det_idx].item()) != 0:
                continue

            cx, cy, w, h, angle_rad = xywhr_tensor[det_idx].cpu().numpy().tolist()
            crop = extract_rotated_crop(image, cx, cy, w, h, angle_rad)
            if crop is None:
                continue

            out_name = f"{image_path.stem}_odometer_{crop_index:02d}.jpg"
            out_path = output_dir / out_name
            cv2.imwrite(str(out_path), crop)
            crop_index += 1
            total_crops += 1

        if crop_index == 0:
            print(f"No class-0 odometer crop: {image_path.name}")
        else:
            print(f"Saved {crop_index} crop(s) from {image_path.name}")

    print(f"Done. Total crops saved: {total_crops}")
    print(f"Output folder: {output_dir}")


if __name__ == "__main__":
    main()
