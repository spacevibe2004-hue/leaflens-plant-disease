"""
calibrate_threshold.py
======================
Helps you choose MIN_CONFIDENCE for the "unsupported / uncertain leaf" guard.

It runs your real models on two folders of images and compares the ensemble's
top-probability (the "confidence" shown in the app):

  --supported  : images of the 5 supported classes  (default: static/samples)
  --other      : images the model was NOT trained for (healthy corn, other
                 plants, random photos ...). Put 10-30 of them in a folder.

For each candidate threshold it prints how many supported images would be
wrongly rejected and how many "other" images would be correctly rejected.

Run from the leaflens_webapp folder:
    python calibrate_threshold.py --other path\\to\\other_leaves
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE.parent))

from PIL import Image                                   # noqa: E402
from src.predict import load_all_models, predict_image  # noqa: E402

EXT = {".jpg", ".jpeg", ".png"}


def confidences(folder, models):
    out = []
    for p in sorted(Path(folder).rglob("*")):
        if p.suffix.lower() not in EXT:
            continue
        res = predict_image(Image.open(p).convert("RGB"), models)
        if not res.get("success"):
            continue
        ens = res["predictions"]["ensemble"]
        top = max((ens.get("proba") or {}).values(), default=0.0) * 100
        out.append((p.name, ens["label"], round(top, 1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--supported", default=str(HERE / "static" / "samples"))
    ap.add_argument("--other", required=True)
    ap.add_argument("--models", default=str(HERE.parent / "models"))
    a = ap.parse_args()

    models = load_all_models(a.models)
    sup = confidences(a.supported, models)
    oth = confidences(a.other, models)
    if not sup or not oth:
        sys.exit("Need at least one image in both folders.")

    print("\nSupported images:")
    for n, lab, c in sup:
        print(f"  {c:5.1f}%  {lab:22s} {n}")
    print("\nOther (unsupported) images:")
    for n, lab, c in oth:
        print(f"  {c:5.1f}%  {lab:22s} {n}")

    print("\nthreshold | supported wrongly rejected | other correctly rejected")
    for t in range(30, 81, 5):
        wrong = sum(c < t for _, _, c in sup)
        right = sum(c < t for _, _, c in oth)
        print(f"  {t:3d}%    | {wrong:3d} of {len(sup):3d}"
              f"              | {right:3d} of {len(oth):3d}")
    print("\nPick a threshold that rejects most 'other' images while keeping "
          "wrong rejections low, then run the app with e.g.:\n"
          "    set MIN_CONFIDENCE=50   (Windows)   or   "
          "export MIN_CONFIDENCE=50")


if __name__ == "__main__":
    main()
