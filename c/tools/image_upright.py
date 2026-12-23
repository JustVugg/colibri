"""The picture as it is meant to be seen (#3433).

A phone stores an upright photo sideways and says so in the EXIF Orientation tag;
Pillow's Image.open gives the stored pixels. Every image path turns the picture
with this before it measures or resizes it."""


def upright(image):
    """`image` with its EXIF Orientation applied (the same image when it has none,
    or when the tag cannot be read)."""
    from PIL import ImageOps
    try:
        return ImageOps.exif_transpose(image) or image
    except Exception:   # noqa: BLE001 - a broken tag: the stored pixels, as before
        return image
