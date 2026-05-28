from pathlib import Path

from PIL import Image


def convert_webp_to_png(directory: str = "odometer") -> None:
	source_dir = Path(directory)

	if not source_dir.exists() or not source_dir.is_dir():
		print(f"Directory not found: {source_dir}")
		return

	webp_files = list(source_dir.glob("*.webp"))
	if not webp_files:
		print(f"No .webp files found in: {source_dir}")
		return

	for webp_file in webp_files:
		png_file = webp_file.with_suffix(".png")
		try:
			with Image.open(webp_file) as img:
				img.save(png_file, "PNG")
			print(f"Converted: {webp_file.name} -> {png_file.name}")
		except Exception as e:
			print(f"Failed: {webp_file.name} ({e})")


if __name__ == "__main__":
	convert_webp_to_png("odometer")
