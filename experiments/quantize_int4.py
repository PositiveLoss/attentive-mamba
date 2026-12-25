"""Write an int4 (or --bits 8) copy of an exported ONNX model: Linear (MatMul) weights in blocks (MatMulNBits), the
rest fp32.

Usage: quantize_int4.py RUN/onnx/model.onnx [--bits 4] [--block 32] [--out RUN/onnx/model.int4.onnx]
Same layers as the int8 export (experiments/export_onnx.py --int8): MatMul nodes with a weight, except the mel
filterbank. Weight-only: activations stay float, so unlike int8 the output does not depend on the batch.
accuracy_level 4 lets ONNX Runtime compute the products in int8 on CPUs that have the instructions (mobile ARM too).
Check accuracy with experiments/lm_eval.py RUN --onnx RUN/onnx/model.int4.onnx.
"""

import argparse
import tempfile
from pathlib import Path

import onnx
from onnxruntime.quantization import quant_pre_process
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--bits", type=int, default=4, choices=(4, 8))
    ap.add_argument("--block", type=int, default=32, help="weights per scale")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or a.model.with_name("model.int4.onnx" if a.bits == 4 else f"model.int8w{a.block}.onnx")
    with tempfile.TemporaryDirectory() as tmp:  # constants -> initializers, as for int8
        pre = Path(tmp) / "pre.onnx"
        quant_pre_process(str(a.model), str(pre), skip_symbolic_shape=True)
        m = onnx.load(str(pre))
    weights = {i.name for i in m.graph.initializer} - {"features.fb"}
    linear = [n.name for n in m.graph.node if n.op_type == "MatMul" and n.input[1] in weights]
    fb = [n.name for n in m.graph.node if n.op_type == "MatMul" and n.input[1] == "features.fb"]
    q = MatMulNBitsQuantizer(
        m,
        bits=a.bits,
        block_size=a.block,
        is_symmetric=True,
        accuracy_level=4,
        nodes_to_include=linear,
        nodes_to_exclude=fb,  # nodes_to_include alone does not keep it out
    )
    q.process()
    q.model.save_model_to_file(str(out), use_external_data_format=False)
    n = sum(node.op_type == "MatMulNBits" for node in onnx.load(str(out), load_external_data=False).graph.node)
    mb = out.stat().st_size / 1e6
    print(f"{out}: {mb:.1f} MB, {n} of {len(linear)} Linear layers in int{a.bits} (block {a.block})")


if __name__ == "__main__":
    main()
