# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Build CWAD-YOLO checkpoints by transferring COCO-pretrained weights instead of training.

A CWAD-YOLO model is stock YOLO26/YOLO11 with three architectural swaps: the stride-2 `Conv` downsamplers become
`DKSCDown`, the neck's parameter-free `Concat` fusions become `LightSDI`, and the 26 line adds a P2/4 detection scale.
Most of the network still has a one-to-one counterpart in a COCO-pretrained checkpoint, so a usable checkpoint can be
assembled without a single gradient step:

1. Every tensor whose key and shape match a pretrained tensor is copied as-is: the whole backbone (C3k2, SPPF, C2PSA)
   and the top-down neck.
2. The Detect head keeps only the pretrained rows of the dataset classes. ACDC and DAWN use car, bus, truck,
   motorcycle, bicycle and person, all of which are COCO classes, so the head carries real object semantics at nc=6
   instead of a random classifier.
3. Each new P3/P4/P5 head level is filled from the source level it replaces; the extra P2 level has no counterpart.
4. `DKSCDown.reduce` takes the centre tap of the 3x3 stride-2 `Conv` it replaced, together with that Conv's BN.
5. Remaining tensors are taken from the same module type at the nearest index when the shape allows it, which recovers
   the bottom-up neck (it shifts by three indices because of the P2 branch). Anything still missing keeps its random
   initialization and `LightSDI`/`DKSCDown` depthwise branches belong there, since they replace parameter-free layers.

Nothing here is trained, so the resulting metrics are a transferred zero-shot baseline, not a paper result. Save the
outputs under distinct run names (the default `-xfer` suffix) to keep them apart from trained runs.

On the CWAD architectures this recovers ~78% of the parameters, but the result still does not detect (measured: 0 mAP
on the DAWN val split, against 0.55 mAP@0.5 for the same transfer into stock YOLO26s). `LightSDI` and the four neck
`DKSCDown`s sit on the main path and have no trained counterpart in any available checkpoint: the only CWAD weights
here stopped after three epochs, and their fusion weights are statistically identical to a fresh initialization. Both
their output scale and their semantics are wrong for the pretrained layers downstream, so the trunk's features are lost
regardless of how much of the rest transfers. Use the stock architecture for a baseline that works, and train the CWAD
fusions before reporting CWAD numbers.

Example:
    python scripts/cwad/transfer_weights.py --model ultralytics/cfg/models/26/yolo26-cwad.yaml \\
        --source weights/yolo26s.pt --name cwad-yolo26s-xfer
    python scripts/cwad/transfer_weights.py --model ultralytics/cfg/models/11/cwad-yolo11.yaml \\
        --source weights/yolo11s.pt --name cwad-yolo11s-xfer
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

import torch
import yaml

from ultralytics import __version__
from ultralytics.nn.tasks import DetectionModel

ROOT = Path(__file__).resolve().parents[2]
HEAD_LEVEL = re.compile(r"((?:one2one_)?cv[23])\.(\d+)\.")  # i.e. 'cv3.1.2.weight' -> ('cv3', '1')


def load_cfg(path: Path, scale: str, nc: int) -> dict:
    """Load a model YAML as a dict with an explicit scale and class count."""
    cfg = yaml.safe_load(path.read_text())
    cfg.update(scale=scale, nc=nc)
    return cfg


def layer_index(key: str) -> int:
    """Return the layer index encoded in a state-dict key, i.e. 'model.19.cv1.conv.weight' -> 19."""
    return int(key.split(".")[1])


def layer_type(model: torch.nn.Module, key: str) -> str:
    """Return the module class name that owns a state-dict key."""
    return type(model.model[layer_index(key)]).__name__


def normalised_suffix(key: str) -> str:
    """Return the key's module path with detection-head levels collapsed, so levels can be matched positionally."""
    return HEAD_LEVEL.sub(r"\1.<level>.", key.split(".", 2)[2])


def fit(
    target: torch.Tensor, donor: torch.Tensor, rows: list[int] | None, n_classes: int, truncate: bool = False
) -> torch.Tensor | None:
    """Return `donor` reshaped to `target`, sliced down to the dataset's class rows and, when `truncate`, to width.

    `truncate` is only used to map a detection level onto the pretrained level it replaces: adding the P2 scale makes
    the head's hidden width depend on the first level's channels (`max(ch[0], min(nc, 100))` in `Detect`), so the
    pretrained head is wider than the CWAD one. Keeping the leading channels then transfers that level's trained head
    down to the width the CWAD model has.
    """
    if donor.shape == target.shape:
        return donor
    if rows is None or target.dim() != donor.dim():
        return None
    if target.shape[0] == len(rows) and donor.shape[0] == n_classes and target.shape[1:] == donor.shape[1:]:
        return donor[rows].clone()  # classification conv over COCO's 80 classes
    if not truncate:
        return None
    if donor.shape[0] < target.shape[0]:
        return None
    class_rows = target.shape[0] == len(rows) and donor.shape[0] == n_classes
    if donor.dim() == 1:  # BN and bias vectors: keep the same leading channels as the conv they belong to
        return (donor[rows] if class_rows else donor[: target.shape[0]]).clone()
    if donor.shape[1] < target.shape[1] or any(d < t for d, t in zip(donor.shape[2:], target.shape[2:])):
        return None
    sliced = donor[rows] if class_rows else donor[: target.shape[0]]
    return (sliced[:, : target.shape[1]] if sliced.shape[1] != target.shape[1] else sliced).clone()


def centre_tap(donor: torch.Tensor, target: torch.Tensor) -> torch.Tensor | None:
    """Turn a 3x3 stride-2 Conv kernel into the 1x1 kernel of the DKSCDown it replaced, keeping the centre tap."""
    if target.dim() != 4 or donor.dim() != 4 or target.shape[2:] != (1, 1) or donor.shape[2:] != (3, 3):
        return None
    if donor.shape[0] != target.shape[0] or donor.shape[1] != target.shape[1]:
        return None
    return donor[:, :, 1, 1].unsqueeze(-1).unsqueeze(-1).contiguous()


def graft(
    target: DetectionModel,
    source: DetectionModel,
    src_names: dict[int, str],
    names: list[str],
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Fill every tensor of `target` from `source` and return the state dict with the provenance of each tensor."""
    tgt_sd, src_sd = target.state_dict(), source.state_dict()
    rows = [next(k for k, v in src_names.items() if v == name) for name in names]
    filled: dict[str, torch.Tensor] = {}
    how: dict[str, str] = {}

    def take(key: str, tensor: torch.Tensor, tag: str) -> None:
        filled[key] = tensor
        how[key] = tag

    for key, tensor in tgt_sd.items():  # 1. identical key and shape
        donor = src_sd.get(key)
        if donor is not None and donor.shape == tensor.shape:
            take(key, donor, "copied")

    for key, tensor in tgt_sd.items():  # 2. Detect classification convs keep the dataset's class rows
        if key in filled or key not in src_sd:
            continue
        sliced = fit(tensor, src_sd[key], rows, len(src_names))
        if sliced is not None:
            take(key, sliced, "class-rows")

    head = target.model[-1]
    src_head = source.model[-1]
    offset = len(getattr(head, "cv3", [])) - len(getattr(src_head, "cv3", []))  # P2 shifts later levels by one
    for key, tensor in tgt_sd.items():  # 3. detection levels line up after the offset
        if key in filled or layer_index(key) != len(target.model) - 1:
            continue
        suffix = HEAD_LEVEL.sub(lambda m: f"{m.group(1)}.{int(m.group(2)) - offset}.", key.split(".", 2)[2])
        donor = src_sd.get(f"model.{len(source.model) - 1}.{suffix}")
        if donor is None:
            continue
        sliced = fit(tensor, donor, rows, len(src_names), truncate=True)
        if sliced is not None:
            take(key, sliced, "head-level")

    for key, tensor in tgt_sd.items():  # 4. DKSCDown.reduce from the stride-2 Conv it replaced
        if key in filled or ".reduce." not in key:
            continue
        donor = src_sd.get(key.replace(".reduce.", "."))
        if donor is None:
            continue
        tapped = centre_tap(donor, tensor)
        tapped = fit(tensor, donor, rows, len(src_names)) if tapped is None else tapped
        if tapped is not None:
            take(key, tapped, "centre-tap")

    donors: dict[str, list[tuple[str, torch.Tensor]]] = {}
    for key, tensor in src_sd.items():  # 5. same module type at the nearest index
        donors.setdefault(normalised_suffix(key), []).append((key, tensor))
    for key, tensor in tgt_sd.items():
        if key in filled:
            continue
        best: tuple[int, torch.Tensor] | None = None
        kind, index = layer_type(target, key), layer_index(key)
        for donor_key, donor in donors.get(normalised_suffix(key), []):
            if layer_type(source, donor_key) != kind:
                continue
            sliced = fit(tensor, donor, rows, len(src_names))
            if sliced is None:
                continue
            distance = abs(layer_index(donor_key) - index)
            if best is None or distance < best[0]:
                best = (distance, sliced)
        if best is not None:
            take(key, best[1], "nearest")

    return filled, how


def report(target: DetectionModel, filled: dict[str, torch.Tensor], how: dict[str, str]) -> float:
    """Print per-layer coverage and return the fraction of parameters that came from the source checkpoint."""
    total = sum(v.numel() for v in target.state_dict().values())
    copied = sum(v.numel() for v in filled.values())
    counts: dict[str, int] = {}
    for tag in how.values():
        counts[tag] = counts.get(tag, 0) + 1
    print(f"transferred {copied / total * 100:.1f}% of {total / 1e6:.2f}M parameters ({counts})")
    for index, module in enumerate(target.model):
        keys = [k for k in target.state_dict() if layer_index(k) == index]
        params = {k: target.state_dict()[k].numel() for k in keys}
        done = sum(params[k] for k in keys if k in filled)
        if keys:
            print(f"  L{index:>2} {type(module).__name__:<10} {done / max(sum(params.values()), 1) * 100:5.1f}%")
    missing = sorted({layer_type(target, k) for k in target.state_dict() if k not in filled})
    print(f"randomly initialised module types: {missing}")
    return copied / total


def main(opt: argparse.Namespace) -> None:
    """Build one transferred CWAD-YOLO checkpoint and write it to `runs/cwad/<name>/weights/best.pt`."""
    project = Path(opt.project_dir).resolve()
    data = yaml.safe_load((project / opt.data).read_text())
    names = [data["names"][i] for i in range(len(data["names"]))]

    source_ckpt = torch.load(opt.source, weights_only=False)
    source = (source_ckpt.get("ema") or source_ckpt["model"]).float()  # stripped runs keep the weights in 'ema'
    target = DetectionModel(load_cfg(project / opt.model, opt.scale, len(names)), nc=len(names), verbose=False)
    params = sum(p.numel() for p in target.parameters()) / 1e6
    src_params = sum(p.numel() for p in source.parameters()) / 1e6
    print(f"{opt.model} @ {opt.scale}: {params:.2f}M params, nc={len(names)}")
    print(f"source {opt.source}: {src_params:.2f}M params, {len(source.names)} classes")

    filled, how = graft(target, source, source.names, names)
    fraction = report(target, filled, how)

    state = target.state_dict()
    state.update(filled)
    target.load_state_dict(state)
    target.names = dict(enumerate(names))
    target.args = {"task": "detect", "imgsz": 512, "data": opt.data, "model": opt.model}

    out = project / "runs/cwad" / opt.name / "weights" / "best.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": target,
            "date": datetime.now().isoformat(),
            "version": __version__,
            "train_args": target.args,
            "transfer": {"source": str(opt.source), "model": opt.model, "scale": opt.scale, "params": fraction},
        },
        out,
    )
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB, {fraction * 100:.1f}% transferred, not trained)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="ultralytics/cfg/models/26/yolo26-cwad.yaml", help="CWAD model YAML")
    parser.add_argument("--source", default="weights/yolo26s.pt", help="pretrained checkpoint to transfer from")
    parser.add_argument("--data", default="ultralytics/cfg/datasets/acdc6.yaml", help="dataset YAML supplying names")
    parser.add_argument("--scale", default="s", help="model scale letter (n, s, m, l, x)")
    parser.add_argument("--name", default="cwad-yolo26s-xfer", help="run directory under runs/cwad")
    parser.add_argument("--project-dir", default=str(ROOT), help="repository root")
    main(parser.parse_args())
