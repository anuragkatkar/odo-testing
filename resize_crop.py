from pathlib import Path

from PIL import Image


CROPS_DIR = Path("crops")
TARGET_WIDTH = 300
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def resize_image_in_place(image_path: Path, target_width: int) -> bool:
    with Image.open(image_path) as img:
        original_width, original_height = img.size

        # Skip invalid or already-target-sized images.
        if original_width <= 0 or original_height <= 0:
            return False
        if original_width == target_width:
            return False

        target_height = max(1, int(round(original_height * (target_width / original_width))))
        resized = img.resize((target_width, target_height), Image.Resampling.LANCZOS)

        save_kwargs = {}
        if image_path.suffix.lower() in {".jpg", ".jpeg"}:
            save_kwargs["quality"] = 95
            save_kwargs["optimize"] = True

        resized.save(image_path, **save_kwargs)
        return True


def main() -> None:
    if not CROPS_DIR.exists() or not CROPS_DIR.is_dir():
        print(f"Folder not found: {CROPS_DIR.resolve()}")
        return

    image_files = sorted(
        path for path in CROPS_DIR.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_files:
        print(f"No supported images found in: {CROPS_DIR.resolve()}")
        return

    resized_count = 0
    skipped_count = 0
    failed_count = 0

    for image_path in image_files:
        try:
            changed = resize_image_in_place(image_path, TARGET_WIDTH)
            if changed:
                resized_count += 1
            else:
                skipped_count += 1
        except Exception as exc:
            failed_count += 1
            print(f"Failed: {image_path.name} -> {exc}")

    print(f"Done. Resized: {resized_count}, Skipped: {skipped_count}, Failed: {failed_count}")


if __name__ == "__main__":
    main()
