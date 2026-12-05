#!/usr/bin/env python3
"""Record the RGB of every case of ``manifest.json`` in the transparency-first loading order.

That order asks whether an image carries transparency before it looks at the mode: an image with an
alpha channel, an ``LA`` or ``PA`` mode or a ``transparency`` entry in its info goes to RGBA and is
pasted over opaque white through that alpha; any other image is taken as RGB as it stands, or
converted to RGB. The EXIF orientation is applied first. The composite row of ``manifest.json`` was
recorded in the other order (an RGB image as it stands, even with a colour key), so the two differ on
a truecolour image with a colour key alone.

The encoded images are built by the case builders of ``generate_decoded_rgb_fixtures.py`` in this
folder; nothing of that generator runs beyond them. Each row names whether its bytes equal the
composite row of ``manifest.json``. Run with Pillow and numpy:

    python3 record_decoded_rgb_transparency_first.py
"""

import base64
import contextlib
import io
import json
import sys
from pathlib import Path

import PIL
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate_decoded_rgb_fixtures as generator  # noqa: E402

WHITE = (255, 255, 255)


def encoded(build, ext: str) -> bytes:
    """The encoded image of a case, as the generator writes it."""
    built = build()
    if isinstance(built, bytes):
        return built
    image, save_kwargs = built
    buffer = io.BytesIO()
    image.save(buffer, format=ext.upper(), **save_kwargs)
    return buffer.getvalue()


def transparency_first(data: bytes) -> Image.Image:
    """The RGB of an encoded image, transparency asked before the mode."""
    image = Image.open(io.BytesIO(data))
    with contextlib.suppress(Exception):
        image = ImageOps.exif_transpose(image)
    image.load()
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image if image.mode == "RGBA" else image.convert("RGBA")
        flat = Image.new("RGB", rgba.size, WHITE)
        flat.paste(rgba, mask=rgba.split()[3])
        return flat
    return image if image.mode == "RGB" else image.convert("RGB")


def main() -> None:
    manifest = {case["name"]: case for case in json.loads((HERE / "manifest.json").read_text())["cases"]}
    rows = []
    for name, ext, build, note in generator.CASES:
        rgb = transparency_first(encoded(build, ext))
        raw = rgb.tobytes()
        rows.append(
            {
                "name": name,
                "note": note,
                "width": rgb.width,
                "height": rgb.height,
                "expected_rgb_base64": base64.b64encode(raw).decode("ascii"),
                "equals_manifest_composite": raw == base64.b64decode(manifest[name]["expected_rgb_base64"]),
            }
        )
    out = HERE / f"pillow-{PIL.__version__}-transparency-first.json"
    recorded = {
        "recorder": "corpus/parity/decoded-rgb/record_decoded_rgb_transparency_first.py",
        "pillow": PIL.__version__,
        "order": "transparency first, then the mode",
        "cases": rows,
    }
    out.write_text(json.dumps(recorded, indent=1) + "\n")
    print(f"{out.name}: {len(rows)} rows, {sum(not r['equals_manifest_composite'] for r in rows)} differ")


if __name__ == "__main__":
    main()
