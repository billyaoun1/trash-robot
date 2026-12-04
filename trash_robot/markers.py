"""The ArUco markers that go on the bin: printable sheets, and the same markers for the sim scene.

    python3 -m trash_robot.markers                 # writes markers/bin_markers.pdf (needs Pillow) + PNGs
    python3 -m trash_robot.markers --scene-xml     # prints the <geom>s for scenes/trash_scene.xml

Print the PDF at 100% ("actual size", not "fit to page"), one sheet per side of the bin, and check
with a ruler that the black square is config.BIN_MARKER_SIZE across (16 cm); if it isn't, put what
you measured in config.py. Tape each sheet flat on a side of the bin, the right way up, with the top
edge of the paper at the rim (that's what config.BIN_RIM_ABOVE_MARKER = 2.5 cm assumes). The sheet
can be cut off below the text. The paper has to stay flat: on a round bin, back it with cardboard.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from trash_robot.config import (BIN_MARKER_DICT, BIN_MARKER_IDS, BIN_MARKER_SIZE, BIN_RIM_ABOVE_MARKER,
                                SIM_BIN_HALF_DEPTH)

OUT = Path(__file__).resolve().parent.parent / "markers"
DPI = 300
PAGE_W, PAGE_H = int(8.5 * DPI), int(11 * DPI)      # US letter, portrait


def bits(marker_id: int) -> np.ndarray:
    """The marker as a 6x6 grid (black border + 4x4 code) seen from the front: True = white cell."""
    a = cv2.aruco
    d = (a.getPredefinedDictionary if hasattr(a, "getPredefinedDictionary") else a.Dictionary_get)(getattr(a, BIN_MARKER_DICT))
    img = a.generateImageMarker(d, marker_id, 6) if hasattr(a, "generateImageMarker") else a.drawMarker(d, marker_id, 6)
    return img > 127


def sheet(marker_id: int) -> np.ndarray:
    """One letter page (greyscale, 300 dpi): the black square BIN_MARKER_SIZE across, its top edge
    BIN_RIM_ABOVE_MARKER below the top of the paper."""
    cell = round(BIN_MARKER_SIZE / 6 / 0.0254 * DPI)
    side = 6 * cell
    top = round(BIN_RIM_ABOVE_MARKER / 0.0254 * DPI)
    left = (PAGE_W - side) // 2
    page = np.full((PAGE_H, PAGE_W), 255, np.uint8)
    page[top:top + side, left:left + side] = np.kron(bits(marker_id), np.ones((cell, cell), bool)) * 255
    n = BIN_MARKER_IDS.index(marker_id) + 1
    lines = [f"Bin marker {n} of {len(BIN_MARKER_IDS)}   (ArUco {BIN_MARKER_DICT[5:]}, id {marker_id})",
             f"Print at 100% / actual size. The black square must measure {BIN_MARKER_SIZE * 1000:.0f} mm across.",
             "Tape flat on one side of the bin, this way up,",
             "with the TOP EDGE OF THE PAPER at the bin's rim.",
             "You can cut the sheet off below this text."]
    y = top + side + round(1.25 * cell)                  # a full cell of white below the square first
    for i, text in enumerate(lines):
        cv2.putText(page, text, (left, y + i * 110), cv2.FONT_HERSHEY_SIMPLEX, 2.0 if i == 0 else 1.6, 0,
                    5 if i == 0 else 4, cv2.LINE_AA)
    return page


def scene_xml(wall=0.205) -> str:
    """<geom>s that put the same sheets on the four sides of the sim bin (a box whose outer faces are
    `wall` from its centre): white sheet, black square, white cells, each 1 mm in front of the last."""
    cell = BIN_MARKER_SIZE / 6
    rim = 2 * SIM_BIN_HALF_DEPTH                         # the sim bin is as tall as it is wide
    zc = rim - BIN_RIM_ABOVE_MARKER - BIN_MARKER_SIZE / 2
    out = []

    def plate(name, n, d, u, z, hw, hh, material):
        r = np.array([-n[1], n[0]])                      # the viewer's right when facing this side
        pos = np.array(n) * d + r * u
        size = (0.0005, hw, hh) if n[0] else (hw, 0.0005, hh)
        out.append(f'      <geom name="{name}" type="box" pos="{pos[0]:.4f} {pos[1]:.4f} {z:.4f}" '
                   f'size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}" material="{material}" contype="0" conaffinity="0"/>')

    for marker_id, (side, n) in zip(BIN_MARKER_IDS, [("px", (1, 0)), ("nx", (-1, 0)), ("py", (0, 1)), ("ny", (0, -1))]):
        out.append(f"      <!-- marker {marker_id} on the {side} side -->")
        sheet_h = 0.21
        plate(f"marker{marker_id}_sheet", n, wall + 0.0005, 0, rim - sheet_h / 2, 0.108, sheet_h / 2, "marker_white")
        plate(f"marker{marker_id}_black", n, wall + 0.0015, 0, zc, BIN_MARKER_SIZE / 2, BIN_MARKER_SIZE / 2, "marker_black")
        for i, j in zip(*np.nonzero(bits(marker_id))):   # row i from the top, column j from the viewer's left
            plate(f"marker{marker_id}_{i}{j}", n, wall + 0.0025, (j - 2.5) * cell, zc + (2.5 - i) * cell,
                  cell / 2, cell / 2, "marker_white")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-xml", action="store_true", help="print the sim scene's marker geoms instead")
    args = ap.parse_args()
    if args.scene_xml:
        print(scene_xml())
        return
    OUT.mkdir(exist_ok=True)
    pages = [sheet(i) for i in BIN_MARKER_IDS]
    for i, page in zip(BIN_MARKER_IDS, pages):
        cv2.imwrite(str(OUT / f"bin_marker_{i}.png"), page)
    try:
        from PIL import Image
    except ImportError:
        print(f"Wrote PNGs to {OUT} (install Pillow for a single PDF). Print each at {DPI} dpi.")
        return
    imgs = [Image.fromarray(p) for p in pages]
    imgs[0].save(OUT / "bin_markers.pdf", save_all=True, append_images=imgs[1:], resolution=DPI)
    print(f"Wrote {OUT / 'bin_markers.pdf'} ({len(pages)} pages) and PNGs.")


if __name__ == "__main__":
    main()
