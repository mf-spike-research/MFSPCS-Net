"""
Export trained MFSPCS-Net or SDBD-Net PyTorch models to ONNX format.

Examples:
    python scripts/export_onnx.py --model mfspcs --spike-length 41 --output outputs/onnx/mfspcs_t41.onnx
    python scripts/export_onnx.py --model mfspcs --spike-length 21 --output outputs/onnx/mfspcs_t21.onnx
    python scripts/export_onnx.py --model sdbd   --spike-length 41 --output outputs/onnx/sdbd_t41.onnx
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from spike_mff.models import MFSPCSNet, SDBDNet


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MFSPCS-Net / SDBD-Net to ONNX")
    parser.add_argument("--model", type=str, required=True, choices=["mfspcs", "sdbd"])
    parser.add_argument("--checkpoint", type=str, default="", help="Optional .pth checkpoint path")
    parser.add_argument("--spike-length", type=int, default=41, help="Input spike length (41 or 21)")
    parser.add_argument("--height", type=int, default=250)
    parser.add_argument("--width", type=int, default=400)
    parser.add_argument("--opset", type=int, default=13)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.model == "mfspcs":
        model = MFSPCSNet(spike_length=args.spike_length)
        if args.checkpoint:
            st = torch.load(args.checkpoint, map_location="cpu")
            model.load_state_dict(st.get("model", st), strict=True)
        model.eval()
        da = torch.zeros(1, args.spike_length, args.height, args.width, dtype=torch.float32)
        db = torch.zeros(1, args.spike_length, args.height, args.width, dtype=torch.float32)
        torch.onnx.export(
            model,
            (da, db),
            str(out_path),
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=["spike_a", "spike_b"],
            output_names=["fused_image"],
        )
    else:
        model = SDBDNet(spike_length=args.spike_length)
        if args.checkpoint:
            st = torch.load(args.checkpoint, map_location="cpu")
            model.load_state_dict(st.get("model", st), strict=True)
        model.eval()
        ds = torch.zeros(1, args.spike_length, args.height, args.width, dtype=torch.float32)
        torch.onnx.export(
            model,
            (ds,),
            str(out_path),
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=["spike_stream"],
            output_names=["focus_mask"],
        )

    print(f"[ONNX] Exported {args.model} (T={args.spike_length}, {args.height}x{args.width}) -> {out_path}")


if __name__ == "__main__":
    main()
