"""Extract the warehouse actor's dense layers for DLL-free visual playback."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    model_path = args.model.resolve()
    output_path = args.output.resolve() if args.output else model_path.with_suffix(".weights.npz")
    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)
    expected_ops = ["Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm"]
    actual_ops = [node.op_type for node in model.graph.node]
    if actual_ops != expected_ops:
        raise RuntimeError(f"Unsupported actor graph: {actual_ops}")
    initializers = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    names = ("0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias", "6.weight", "6.bias")
    missing = [name for name in names if name not in initializers]
    if missing:
        raise RuntimeError(f"Actor graph is missing initializers: {missing}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **{name.replace(".", "_"): initializers[name] for name in names})
    print(f"SUCCESS: extracted exact ONNX actor weights to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
