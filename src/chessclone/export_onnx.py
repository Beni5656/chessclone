"""Export a fine-tuned model to ONNX for the in-browser demo (web/).

ONNX is a portable model format; ONNX Runtime Web runs it in the visitor's browser, so
the demo needs no server.

Steps
1. Export only the move-prediction output of the network to ONNX (fp32).
2. Shrink it ~4x with *weight-only int8 quantization*: each large weight matrix is
   stored as 8-bit integers plus one float scale per output channel, and a
   DequantizeLinear node turns it back into floats at load time. Activations stay fp32.
3. Write web/model/meta.json with the move vocabulary and rating buckets the
   browser code needs to encode positions exactly like Python does.
4. Check the int8 model against the PyTorch model on validation positions and report
   how often their top moves agree (so the demo plays like the evaluated model).

Why the workarounds: on this machine Windows Smart App Control blocks the compiled
part of the `onnx` package. PyTorch's TorchScript exporter only needs `onnx` for an
optional step that inserts custom onnxscript functions (this model has none), so that
step is skipped; and the ONNX protobuf classes are pure Python, so they are loaded
directly from their file instead of through `import onnx`.

Usage:
    python -m chessclone.export_onnx models/personal/beni0995_full.pt --out web/model
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from chessclone import maia


def _load_onnx_proto():
    """Load onnx's generated protobuf module without importing the onnx package."""
    spec = importlib.util.find_spec("onnx")
    if spec is None or spec.submodule_search_locations is None:
        raise ImportError("The onnx package must be installed (its compiled part need not load).")
    path = Path(next(iter(spec.submodule_search_locations))) / "onnx_ml_pb2.py"
    mod_spec = importlib.util.spec_from_file_location("onnx_ml_pb2_standalone", path)
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    return module


class PolicyOnly(torch.nn.Module):
    """Maia-2 returns (move logits, side info, value); the demo needs only the first."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, boards, elo_self, elo_oppo):
        return self.net(boards, elo_self, elo_oppo)[0]


def export_fp32(net: torch.nn.Module, path: Path) -> None:
    from torch.onnx._internal.torchscript_exporter import utils as ts_utils

    # Skip the onnxscript-function step (needs the blocked onnx package; no-op here).
    ts_utils.onnx_proto_utils._add_onnxscript_fn = lambda model_bytes, custom_opsets: model_bytes

    example = (torch.zeros(1, 18, 8, 8), torch.tensor([5]), torch.tensor([5]))
    torch.onnx.export(
        PolicyOnly(net).eval(),
        example,
        str(path),
        dynamo=False,
        opset_version=17,
        input_names=["boards", "elo_self", "elo_oppo"],
        output_names=["logits"],
        dynamic_axes={k: {0: "n"} for k in ["boards", "elo_self", "elo_oppo", "logits"]},
    )


TENSOR_FLOAT, TENSOR_INT8 = 1, 3  # onnx TensorProto.DataType values


def quantize_weights(src: Path, dst: Path, min_elements: int = 4096) -> tuple[int, int]:
    """Weight-only per-channel symmetric int8 quantization of MatMul/Gemm/Conv weights.
    Returns (number of tensors quantized, number left as fp32)."""
    pb = _load_onnx_proto()
    model = pb.ModelProto()
    model.ParseFromString(src.read_bytes())
    graph = model.graph

    consumers: dict[str, list] = {}
    for node in graph.node:
        for i, name in enumerate(node.input):
            consumers.setdefault(name, []).append((node, i))

    def channel_axis(name: str, dims: list[int]) -> int | None:
        uses = consumers.get(name, [])
        if len(uses) != 1:
            return None
        node, idx = uses[0]
        if node.op_type == "MatMul" and idx == 1 and len(dims) == 2:
            return 1  # weight is (in, out)
        if node.op_type == "Gemm" and idx == 1 and len(dims) == 2:
            trans_b = next((a.i for a in node.attribute if a.name == "transB"), 0)
            return 0 if trans_b else 1
        if node.op_type == "Conv" and idx == 1:
            return 0  # weight is (out, in, kh, kw)
        return None

    new_inits, dq_nodes, n_q, n_keep = [], [], 0, 0
    for init in graph.initializer:
        dims = list(init.dims)
        axis = channel_axis(init.name, dims) if init.data_type == TENSOR_FLOAT else None
        if axis is None or int(np.prod(dims)) < min_elements:
            new_inits.append(init)
            n_keep += 1
            continue

        w = np.frombuffer(init.raw_data, dtype=np.float32).reshape(dims)
        reduce_axes = tuple(a for a in range(w.ndim) if a != axis)
        scale = np.abs(w).max(axis=reduce_axes) / 127.0
        scale[scale == 0] = 1.0
        shape = [1] * w.ndim
        shape[axis] = -1
        q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)

        q_init = pb.TensorProto(name=f"{init.name}_q", data_type=TENSOR_INT8, dims=dims, raw_data=q.tobytes())
        s_init = pb.TensorProto(name=f"{init.name}_scale", data_type=TENSOR_FLOAT, dims=[len(scale)], raw_data=scale.astype(np.float32).tobytes())
        z_init = pb.TensorProto(name=f"{init.name}_zp", data_type=TENSOR_INT8, dims=[len(scale)], raw_data=np.zeros(len(scale), np.int8).tobytes())
        new_inits += [q_init, s_init, z_init]
        dq = pb.NodeProto(op_type="DequantizeLinear", name=f"{init.name}_dequant", input=[q_init.name, s_init.name, z_init.name], output=[init.name])
        dq.attribute.append(pb.AttributeProto(name="axis", type=pb.AttributeProto.INT, i=axis))
        dq_nodes.append(dq)
        n_q += 1

    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(dq_nodes + nodes)  # dequantize first, so every consumer sees a float weight
    dst.write_bytes(model.SerializeToString())
    return n_q, n_keep


def check_agreement(net: torch.nn.Module, onnx_path: Path, val_csv: Path, elo_offset: int, n: int) -> dict:
    import onnxruntime as ort

    df = pd.read_csv(val_csv).sample(n, random_state=0)
    enc = [maia.encode(r.fen, r.player_elo + elo_offset, r.opponent_elo + elo_offset, r.played) for r in df.itertuples()]
    boards = torch.stack([e.board for e in enc])
    es = torch.tensor([e.elo_self for e in enc])
    eo = torch.tensor([e.elo_oppo for e in enc])
    legal = torch.stack([e.legal_mask for e in enc]).bool()
    target = torch.tensor([e.move_index for e in enc])

    with torch.no_grad():
        ref = PolicyOnly(net)(boards, es, eo).masked_fill(~legal, -1e9)
    sess = ort.InferenceSession(str(onnx_path))
    got = torch.from_numpy(sess.run(None, {"boards": boards.numpy(), "elo_self": es.numpy(), "elo_oppo": eo.numpy()})[0]).masked_fill(~legal, -1e9)
    return {
        "positions": n,
        "top_move_agreement": (ref.argmax(1) == got.argmax(1)).float().mean().item(),
        "torch_accuracy": (ref.argmax(1) == target).float().mean().item(),
        "onnx_accuracy": (got.argmax(1) == target).float().mean().item(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, default=Path("web/model"))
    p.add_argument("--val", type=Path, default=None, help="validation CSV for the agreement check")
    p.add_argument("--check-positions", type=int, default=2000)
    args = p.parse_args()

    net, meta = maia.load_personal(args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    fp32 = args.out / "model_fp32.onnx"
    int8 = args.out / "model.onnx"

    export_fp32(net, fp32)
    n_q, n_keep = quantize_weights(fp32, int8)
    print(f"quantized {n_q} weight tensors, kept {n_keep} small/other tensors as fp32")
    print(f"size: fp32 {fp32.stat().st_size / 1e6:.1f} MB -> int8 {int8.stat().st_size / 1e6:.1f} MB")

    report = None
    if args.val is not None:
        report = check_agreement(net, int8, args.val, int(meta["elo_offset"]), args.check_positions)
        print(json.dumps(report, indent=2))
    fp32.unlink()

    (args.out / "meta.json").write_text(
        json.dumps(
            {
                "moves": maia.ALL_MOVES,
                "elo_buckets": {"start": 1100, "end": 2000, "step": 100},
                "elo_offset": int(meta["elo_offset"]),
                "model_type": meta["model_type"],
                "n_train_games": int(meta["n_train_games"]),
                "quantization_check": report,
            }
        ),
        encoding="utf-8",
    )
    print(f"wrote {int8} and {args.out / 'meta.json'}")


if __name__ == "__main__":
    main()
