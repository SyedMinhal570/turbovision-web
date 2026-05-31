"""
TurboVision Web — prepare_model.py
===================================
Exports YOLOv8n to ONNX (FP32) for browser inference via ONNX Runtime Web.

Usage:
    python prepare_model.py                # FP32 export (default)
    python prepare_model.py --int8         # also produces INT8 quantized variant (~3 MB)

Requirements:
    pip install ultralytics onnx onnxruntime

Output:
    model/yolov8n-fp32.onnx   (~12 MB)
    model/yolov8n-int8.onnx   (~ 3 MB, only with --int8 flag)
"""

import argparse
import shutil
from pathlib import Path

# ─── CLI ──────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Export YOLOv8n to ONNX for TurboVision Web")
parser.add_argument('--int8', action='store_true', help='Also export INT8 quantized model')
parser.add_argument('--model', default='yolov8n.pt', help='Ultralytics model name or .pt path')
args = parser.parse_args()

# ─── Paths ────────────────────────────────────────────────
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

FP32_DST = MODEL_DIR / "yolov8n-fp32.onnx"
INT8_DST = MODEL_DIR / "yolov8n-int8.onnx"

# ─── FP32 Export ──────────────────────────────────────────
def export_fp32(model_name: str) -> Path:
    from ultralytics import YOLO

    print(f"\n[1/3] Loading model: {model_name}")
    model = YOLO(model_name)

    print("[2/3] Exporting to ONNX (FP32, opset 12, raw output, onnxsim) …")
    model.export(
        format   = 'onnx',
        nms      = False,       # keep raw output; JS handles NMS
        opset    = 12,          # max opset supported by ONNX Runtime Web 1.19
        simplify = True,        # onnxsim: folds constants, removes dead nodes
        dynamic  = False,       # fixed batch=1 for best WASM perf
        half     = False,       # FP32 for maximum browser compatibility
    )

    # Ultralytics saves next to .pt — find and move
    candidates = list(Path('.').glob('*.onnx')) + list(Path('.').rglob('*.onnx'))
    src = next((p for p in candidates if 'yolov8' in p.name.lower()), None)
    if src is None:
        raise FileNotFoundError("ONNX export file not found. Check Ultralytics output.")

    src.rename(FP32_DST)
    size_mb = FP32_DST.stat().st_size / 1e6
    print(f"[3/3] Saved → {FP32_DST}  ({size_mb:.1f} MB)")
    return FP32_DST


# ─── INT8 Quantization ────────────────────────────────────
def export_int8(fp32_path: Path) -> Path:
    """
    Post-training static quantization using ONNX Runtime.
    Reduces model size ~4× with minimal accuracy loss on COCO.
    INT8 is supported by ONNX Runtime Web WASM backend.
    """
    print("\n[INT8] Quantizing FP32 model …")
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        print("  → onnxruntime not installed. Run: pip install onnxruntime")
        return None

    quantize_dynamic(
        model_input   = str(fp32_path),
        model_output  = str(INT8_DST),
        weight_type   = QuantType.QUInt8,
    )
    size_mb = INT8_DST.stat().st_size / 1e6
    print(f"  → Saved INT8 model → {INT8_DST}  ({size_mb:.1f} MB)")
    print("  → Add <option value='yolov8n-int8.onnx'>YOLOv8n INT8 (3MB)</option> to index.html")
    return INT8_DST


# ─── Validation ───────────────────────────────────────────
def validate_onnx(path: Path):
    print(f"\n[Validate] Checking {path.name} …")
    try:
        import onnx
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
        # Print input/output shapes
        for inp in model.graph.input:
            dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
            print(f"  Input  '{inp.name}': {dims}")
        for out in model.graph.output:
            dims = [d.dim_value for d in out.type.tensor_type.shape.dim]
            print(f"  Output '{out.name}': {dims}")
        print("  ✅ ONNX model is valid")
    except ImportError:
        print("  (install onnx for validation: pip install onnx)")
    except Exception as e:
        print(f"  ⚠️  Validation warning: {e}")


# ─── Main ─────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  TurboVision Web — Model Exporter")
    print("=" * 55)

    fp32_path = export_fp32(args.model)
    validate_onnx(fp32_path)

    if args.int8:
        int8_path = export_int8(fp32_path)
        if int8_path:
            validate_onnx(int8_path)

    print("\n" + "=" * 55)
    print("  Done! Place the model/ folder next to index.html.")
    print("  Serve with: python -m http.server 8080")
    print("  Open:       http://localhost:8080")
    print("=" * 55)