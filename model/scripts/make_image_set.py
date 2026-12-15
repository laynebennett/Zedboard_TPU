"""Make the SD-card image set for the board benchmark: N Imagenette validation photos (real ImageNet
photos of 10 classes), each with TFLite's expected classifier output and its true label.

    .venv/Scripts/python.exe -I model/scripts/make_image_set.py \
        model/datasets/imagenette_download/imagenette2-320.tgz --out model/datasets/imagenette_set --count 1000

Imagenette (fast.ai, Apache 2.0): https://github.com/fastai/imagenette. The archive is read in place;
only the validation photos that are used get decoded.

Each photo is center-cropped to a square and resized to 224x224 (bilinear), the model's uint8 input.
TFLite then runs it with its reference kernels (the bit-exact setup the golden data uses), and the
script keeps the int8 output of the classifier (layer 29, 1001 logits), which is what the board's TPU
produces. On the board, every image's logits must match these bytes exactly.

Writes to --out:
    TPU_SET.BIN   the file to copy to the SD card's root (8.3 name, so no long-file-name support needed)
    TPU_SET.TXT   one line per record: index, label, tflite top-1, source photo

TPU_SET.BIN, little-endian:
    header (512 bytes): "TPUSET01", u32 count, u32 record_bytes, u32 input_bytes, u32 logits_bytes,
                        u32 input_off, u32 logits_off, u32 label_off, then zeros
    count records of record_bytes (152064 = 297 sectors), each:
        [0, 150528)          input image, uint8 224x224x3 (HWC)
        [150528, 151529)     expected layer-29 logits, int8 x 1001
        [151552, 151556)     true class, int32 (index into imagenet_labels.txt, 0 = background)
        [151556, 151560)     tflite top-1 from the logits, int32
"""
import argparse
import io
import struct
import sys
import tarfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_tflite  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "model" / "mobilenet_v1" / "tf2_mobilenet_v1_1.0_224_ptq.tflite"
LOGITS_LAYER = 29

# imagenette class folder -> index in imagenet_labels.txt (line number - 1; 0 is background)
CLASSES = {
    "n01440764": 1,    # tench
    "n02102040": 218,  # English springer
    "n02979186": 483,  # cassette player
    "n03000684": 492,  # chain saw
    "n03028079": 498,  # church
    "n03394916": 567,  # French horn
    "n03417042": 570,  # garbage truck
    "n03425413": 572,  # gas pump
    "n03445777": 575,  # golf ball
    "n03888257": 702,  # parachute
}

HEADER_BYTES = 512
INPUT_BYTES = 224 * 224 * 3
LOGITS_BYTES = 1001
INPUT_OFF, LOGITS_OFF, LABEL_OFF = 0, INPUT_BYTES, INPUT_BYTES + 1024
RECORD_BYTES = INPUT_BYTES + 1536


def to_input(data):
    from PIL import Image
    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(img.resize((224, 224), Image.BILINEAR), dtype=np.uint8)


def pick(archive, count):
    """count validation photos, the same number from each class, in a fixed order."""
    with tarfile.open(archive) as tar:
        names = [m for m in tar.getmembers() if m.isfile() and "/val/" in m.name and m.name.endswith(".JPEG")]
        per = -(-count // len(CLASSES))
        chosen = []
        for wnid in sorted(CLASSES):
            mine = sorted((m for m in names if f"/val/{wnid}/" in m.name), key=lambda m: m.name)
            if len(mine) < per:
                sys.exit(f"only {len(mine)} validation photos of {wnid}, need {per}")
            step = len(mine) / per
            chosen += [(m, CLASSES[wnid]) for m in (mine[int(i * step)] for i in range(per))]
        chosen = chosen[:count]
        # interleave the classes so any prefix of the set is balanced
        order = sorted(range(len(chosen)), key=lambda i: (i % per, i // per))
        return [(chosen[i][0].name, tar.extractfile(chosen[i][0]).read(), chosen[i][1]) for i in order]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archive", type=Path, help="imagenette2-320.tgz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=1000)
    args = ap.parse_args()

    interp, layers = export_tflite.parse(MODEL)[:2]  # reference kernels, every tensor kept
    logits_tensor = layers[LOGITS_LAYER]["output_tensor"]
    in_index = interp.get_input_details()[0]["index"]

    photos = pick(args.archive, args.count)
    args.out.mkdir(parents=True, exist_ok=True)
    top1_ok = top5_ok = 0
    lines = []
    with open(args.out / "TPU_SET.BIN", "wb") as f:
        f.write(struct.pack("<8s7I", b"TPUSET01", len(photos), RECORD_BYTES, INPUT_BYTES, LOGITS_BYTES,
                            INPUT_OFF, LOGITS_OFF, LABEL_OFF).ljust(HEADER_BYTES, b"\0"))
        for n, (name, data, label) in enumerate(photos):
            x = to_input(data)
            interp.set_tensor(in_index, x[None])
            interp.invoke()
            logits = interp.get_tensor(logits_tensor).reshape(-1).astype(np.int8)
            assert logits.size == LOGITS_BYTES
            order = np.argsort(-logits.astype(np.int32), kind="stable")
            top1 = int(order[0])
            top1_ok += top1 == label
            top5_ok += label in order[:5]
            rec = bytearray(RECORD_BYTES)
            rec[INPUT_OFF:INPUT_OFF + INPUT_BYTES] = x.tobytes()
            rec[LOGITS_OFF:LOGITS_OFF + LOGITS_BYTES] = logits.tobytes()
            rec[LABEL_OFF:LABEL_OFF + 8] = struct.pack("<ii", label, top1)
            f.write(rec)
            lines.append(f"{n} {label} {top1} {name.split('/', 1)[-1]}")
            if (n + 1) % 100 == 0:
                print(f"  {n + 1}/{len(photos)}: top-1 {top1_ok / (n + 1):.1%}, top-5 {top5_ok / (n + 1):.1%}")
    (args.out / "TPU_SET.TXT").write_text("index label tflite_top1 photo\n" + "\n".join(lines) + "\n")
    size = (args.out / "TPU_SET.BIN").stat().st_size
    print(f"wrote {args.out / 'TPU_SET.BIN'} ({len(photos)} images, {size / 2**20:.1f} MB); "
          f"tflite accuracy on them: top-1 {top1_ok / len(photos):.1%}, top-5 {top5_ok / len(photos):.1%}")


if __name__ == "__main__":
    main()
