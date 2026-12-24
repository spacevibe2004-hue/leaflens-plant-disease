"""
make_samples.py — copies a few leaf photos from your dataset into static/samples/
so the "Try a sample" buttons appear on the home page.

Run from inside the web app folder:
    python make_samples.py
Optional: python make_samples.py "A:\\path\\to\\images"   (search a different folder)
"""
import re, shutil, sys
from pathlib import Path

HERE     = Path(__file__).parent.resolve()
SEARCH   = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "data"
OUT      = HERE / "static" / "samples"
EXTS     = {".jpg", ".jpeg", ".png"}
MAX_MB   = 2
WANT     = 6

if not SEARCH.exists():
    sys.exit(f"Folder not found: {SEARCH}\nPass the folder that holds your leaf images as an argument.")

OUT.mkdir(parents=True, exist_ok=True)
seen, copied = set(), 0
for img in sorted(SEARCH.rglob("*")):
    if copied >= WANT:
        break
    if img.suffix.lower() not in EXTS or img.stat().st_size > MAX_MB * 1024 * 1024:
        continue
    group = img.parent.name                      # usually the class name
    if group in seen:
        continue
    seen.add(group)
    safe = re.sub(r"[^A-Za-z0-9]+", "_", group).strip("_") or f"sample_{copied+1}"
    shutil.copy2(img, OUT / f"{safe}{img.suffix.lower()}")
    print("copied:", img, "->", f"{safe}{img.suffix.lower()}")
    copied += 1

print(f"\nDone. {copied} sample image(s) in {OUT}")
if copied == 0:
    print("No images found. Pass the folder that contains your leaf photos as an argument.")
