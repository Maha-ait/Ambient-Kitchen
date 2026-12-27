"""Windows fallback: train an EfficientNet-Lite0 head without TensorFlow installs.

Uses the official LiteRT feature extractor, NumPy Adam, and schema object APIs.
The Colab script remains the MediaPipe Model Maker training implementation.
This local training path freezes the identical EfficientNet-Lite0 architecture,
trains 10 head epochs on three cached augmentation views, and exports FP16
constant weights with FLOAT32 I/O, metadata and the Android whitelist manifest.
It produces a development model; public-data validation is not retail validation.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import flatbuffers
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from ai_edge_litert.interpreter import Interpreter
from ai_edge_litert import schema_py_generated as schema
import metadata_schema_py_generated as metadata

from train_indian_produce_colab import ALLOWED_PRODUCE, split_files


def pack(model):
    builder = flatbuffers.Builder(20_000_000)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    return bytes(builder.Output())


def constant(model, name, values):
    data = np.asarray(values, dtype=np.float32)
    buffer = schema.BufferT()
    buffer.data = np.frombuffer(data.tobytes(), np.uint8)
    tensor = schema.TensorT()
    tensor.name = name.encode()
    tensor.type = schema.TensorType.FLOAT32
    tensor.shape = list(data.shape) or [1]
    tensor.buffer = len(model.buffers)
    model.buffers.append(buffer)
    graph = model.subgraphs[0]
    graph.tensors.append(tensor)
    return len(graph.tensors) - 1


def add_normalization_bridge(model):
    """Official model metadata: (RGB-127)/128. App contract: (RGB-127.5)/127.5."""
    graph = model.subgraphs[0]
    input_index = int(graph.inputs[0])
    scale = constant(model, "app_input_scale", [127.5 / 128.0])
    offset = constant(model, "app_input_offset", [0.5 / 128.0])
    ops = []
    previous = input_index
    for name, code, options_type, options, right in [
        ("scaled_rgb", schema.BuiltinOperator.MUL, schema.BuiltinOptions.MulOptions, schema.MulOptionsT(), scale),
        ("backbone_rgb", schema.BuiltinOperator.ADD, schema.BuiltinOptions.AddOptions, schema.AddOptionsT(), offset),
    ]:
        tensor = copy.deepcopy(graph.tensors[input_index])
        tensor.name = name.encode()
        tensor.buffer = 0
        graph.tensors.append(tensor)
        output_index = len(graph.tensors) - 1
        opcode = schema.OperatorCodeT()
        opcode.builtinCode = opcode.deprecatedBuiltinCode = code
        opcode.version = 1
        model.operatorCodes.append(opcode)
        op = schema.OperatorT()
        op.opcodeIndex = len(model.operatorCodes) - 1
        op.inputs = [previous, right]
        op.outputs = [output_index]
        op.builtinOptionsType, op.builtinOptions = options_type, options
        ops.append(op)
        previous = output_index
    for op in graph.operators:
        op.inputs = [previous if index == input_index else int(index) for index in op.inputs]
    graph.operators = ops + graph.operators


def quantize_fp16(model):
    """Standard FP16 constant storage + DEQUANTIZE-to-FLOAT32 execution graph."""
    graph = model.subgraphs[0]
    opcode = schema.OperatorCodeT()
    opcode.builtinCode = opcode.deprecatedBuiltinCode = schema.BuiltinOperator.DEQUANTIZE
    opcode.version = 2
    model.operatorCodes.append(opcode)
    decode_ops = []
    for index, tensor in list(enumerate(graph.tensors)):
        original_buffer = model.buffers[tensor.buffer]
        if tensor.type != schema.TensorType.FLOAT32 or original_buffer.data is None or not len(original_buffer.data):
            continue
        values = np.frombuffer(bytes(original_buffer.data), dtype="<f4")
        packed = values.astype("<f2")
        if not np.isfinite(packed).all():
            raise ValueError("FP16 constant overflow")
        half = copy.deepcopy(tensor)
        half.name = tensor.name + b"_fp16"
        half.type = schema.TensorType.FLOAT16
        buffer = schema.BufferT()
        buffer.data = np.frombuffer(packed.tobytes(), np.uint8)
        half.buffer = len(model.buffers)
        model.buffers.append(buffer)
        graph.tensors.append(half)
        original_buffer.data = None
        tensor.buffer = 0
        op = schema.OperatorT()
        op.opcodeIndex = len(model.operatorCodes) - 1
        op.inputs, op.outputs = [len(graph.tensors) - 1], [index]
        decode_ops.append(op)
    graph.operators = decode_ops + graph.operators
    return len(decode_ops)


def embed_metadata(model, labels):
    existing = next(x for x in model.metadata if x.name == b"TFLITE_METADATA")
    md = metadata.ModelMetadataT.InitFromObj(metadata.ModelMetadata.GetRootAsModelMetadata(bytes(model.buffers[existing.buffer].data), 0))
    md.name = "Indian produce — EfficientNet-Lite0"
    md.version = "development-1"
    md.author = "Offline Retail Scanner project; backbone by TensorFlow"
    md.description = "Frozen EfficientNet-Lite0 with a trained produce/rejection head. See training-report.json and DATA_SOURCES.md for evaluation limits and dataset attribution."
    md.license = "Backbone: Apache-2.0. Training images: CC BY 4.0 and CC BY 2.0; see DATA_SOURCES.md."
    md.minParserVersion = "1.0.0"
    graph_md = md.subgraphMetadata[0]
    input_md = graph_md.inputTensorMetadata[0]
    input_md.description = "FLOAT32 RGB [1,224,224,3], (channel-127.5)/127.5."
    input_md.processUnits[0].options.mean = [127.5]
    input_md.processUnits[0].options.std = [127.5]
    input_md.stats.min, input_md.stats.max = [-1.0], [1.0]
    output_md = graph_md.outputTensorMetadata[0]
    output_md.name = "produce_probabilities"
    output_md.description = "Raw softmax probabilities in produce_labels.txt order, including the blocked non-food class."
    label_file = metadata.AssociatedFileT()
    label_file.name = "produce_labels.txt"
    label_file.description = "Exact classifier output-index order."
    label_file.type = metadata.AssociatedFileType.TENSOR_AXIS_LABELS
    output_md.associatedFiles = [label_file]
    builder = flatbuffers.Builder(4096)
    builder.Finish(md.Pack(builder), file_identifier=b"M001")
    model.buffers[existing.buffer].data = np.frombuffer(bytes(builder.Output()), np.uint8)
    archive = io.BytesIO(pack(model))
    with zipfile.ZipFile(archive, "a", compression=zipfile.ZIP_STORED) as zip:
        zip.writestr("produce_labels.txt", "\n".join(labels) + "\n")
    return archive.getvalue()


def softmax(values):
    values = values - values.max(axis=1, keepdims=True)
    values = np.exp(values)
    return values / values.sum(axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    labels, train, validation = split_files(args.dataset)
    if set(labels) != set(ALLOWED_PRODUCE) | {"unknown_non_food"}:
        raise ValueError("Require all seven produce classes and the real non-food rejection class.")
    original = args.backbone.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(original, 0))
    graph = model.subgraphs[0]
    fc, final = graph.operators[-2:]
    fc_code = model.operatorCodes[fc.opcodeIndex]
    assert max(fc_code.builtinCode, fc_code.deprecatedBuiltinCode) == schema.BuiltinOperator.FULLY_CONNECTED
    feature_index = int(fc.inputs[0])
    assert list(graph.tensors[feature_index].shape) == [1, 1280]
    add_normalization_bridge(model)
    feature_model = copy.deepcopy(model)
    feature_model.subgraphs[0].operators = feature_model.subgraphs[0].operators[:-2]
    feature_model.subgraphs[0].outputs = [feature_index]
    extractor = Interpreter(model_content=pack(feature_model), num_threads=4)
    extractor.allocate_tensors()
    input_index = extractor.get_input_details()[0]["index"]
    rng = np.random.default_rng(42)

    def image_array(path, augment):
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            if augment:
                if rng.random() < 0.5:
                    image = ImageOps.mirror(image)
                image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(0.95, 1.05)))
            image = image.resize((224, 224), Image.Resampling.BILINEAR)
            return ((np.asarray(image, dtype=np.float32) - 127.5) / 127.5)[None]

    def extract(rows, training):
        features, targets = [], []
        for position, (path, label) in enumerate(rows):
            for view in range(3 if training else 1):
                extractor.set_tensor(input_index, image_array(path, view > 0))
                extractor.invoke()
                features.append(extractor.get_tensor(feature_index)[0])
                targets.append(label)
            if position % 100 == 0:
                print("Features", "train" if training else "validation", position, "/", len(rows), flush=True)
        return np.asarray(features, np.float32), np.asarray(targets, np.int32)

    x, y = extract(train, True)
    vx, vy = extract(validation, False)
    mean, std = x.mean(axis=0), np.maximum(x.std(axis=0), 0.05)
    normalized = (x - mean) / std
    weights = rng.normal(0, 0.01, (1280, len(labels))).astype(np.float32)
    bias = np.zeros(len(labels), np.float32)
    mw, vw = np.zeros_like(weights), np.zeros_like(weights)
    mb, vb = np.zeros_like(bias), np.zeros_like(bias)
    count = np.bincount(y, minlength=len(labels))
    class_weight = len(y) / (len(labels) * count)
    steps = 0
    history = []
    for epoch in range(10):
        for batch in np.array_split(rng.permutation(len(y)), max(1, int(np.ceil(len(y) / 64)))):
            probabilities = softmax(normalized[batch] @ weights + bias)
            target = np.eye(len(labels), dtype=np.float32)[y[batch]] * 0.95 + 0.05 / len(labels)
            gradient = (probabilities - target) * class_weight[y[batch], None] / len(batch)
            gw = normalized[batch].T @ gradient + 0.0001 * weights
            gb = gradient.sum(axis=0)
            steps += 1
            for parameter, first, second, derivative in [(weights, mw, vw, gw), (bias, mb, vb, gb)]:
                first *= 0.9
                first += 0.1 * derivative
                second *= 0.999
                second += 0.001 * derivative * derivative
                parameter -= 0.003 * (first / (1 - 0.9 ** steps)) / (np.sqrt(second / (1 - 0.999 ** steps)) + 1e-8)
        vprob = softmax(((vx - mean) / std) @ weights + bias)
        accuracy = float(np.mean(vprob.argmax(axis=1) == vy))
        history.append(accuracy)
        print(f"Epoch {epoch + 1}/10 validation accuracy={accuracy:.4f}", flush=True)
    folded_w = weights / std[:, None]
    folded_b = bias - (mean / std) @ weights
    for index, data in [(int(fc.inputs[1]), folded_w.T), (int(fc.inputs[2]), folded_b)]:
        tensor = graph.tensors[index]
        tensor.shape = list(data.shape)
        model.buffers[tensor.buffer].data = np.frombuffer(np.asarray(data, dtype="<f4").tobytes(), np.uint8)
    for op in (fc, final):
        for index in op.outputs:
            graph.tensors[index].shape = [1, len(labels)]
            graph.tensors[index].shapeSignature = None
    fp16_count = quantize_fp16(model)
    artifact = embed_metadata(model, labels)
    output_model = args.output / "custom_indian_produce.tflite"
    output_model.write_bytes(artifact)
    deployed = Interpreter(model_content=artifact, num_threads=4)
    deployed.allocate_tensors()
    din, dout = deployed.get_input_details()[0], deployed.get_output_details()[0]
    assert din["dtype"] == dout["dtype"] == np.float32
    assert list(din["shape"]) == [1, 224, 224, 3] and list(dout["shape"]) == [1, len(labels)]
    expected = softmax(vx @ folded_w + folded_b)
    scores, durations = [], []
    for path, _ in validation:
        deployed.set_tensor(din["index"], image_array(path, False))
        started = time.perf_counter()
        deployed.invoke()
        durations.append(1000 * (time.perf_counter() - started))
        scores.append(deployed.get_tensor(dout["index"])[0])
    scores = np.asarray(scores)
    parity = float(np.max(np.abs(scores - expected)))
    if parity > 0.035:
        raise ValueError(f"FP16 export parity failed: max absolute difference {parity}")
    winner = scores.argmax(axis=1)
    accepted = (scores.max(axis=1) > 0.60) & (winner != labels.index("unknown_non_food"))
    nonfood = vy == labels.index("unknown_non_food")
    confusion = np.zeros((len(labels), len(labels)), np.int32)
    np.add.at(confusion, (vy, winner), 1)
    report = {
        "status": "development model; retail-device validation still required",
        "trainer": "Windows LiteRT frozen EfficientNet-Lite0 + NumPy Adam head; Colab MediaPipe trainer also supplied",
        "epochs": 10, "frozen_backbone": True, "seed": 42,
        "augmentation": "original plus two cached random horizontal-flip/brightness +/-5% views per training image; validation unaugmented",
        "split": "seeded per-class 80/20 on original files; source-session/near-duplicate leakage is not excluded",
        "train_originals": len(train), "validation_originals": len(validation), "labels": labels,
        "per_class_counts": {label: {"train": sum(y == index) // 3, "validation": int(sum(vy == index))} for index, label in enumerate(labels)},
        "epoch_validation_accuracy": history, "fp16_validation_accuracy": float(np.mean(winner == vy)),
        "fp16_max_probability_difference": parity, "fp16_constant_tensors": fp16_count,
        "confidence_threshold": 0.60, "accepted_validation_count": int(accepted.sum()),
        "accepted_validation_accuracy": float(np.mean(winner[accepted] == vy[accepted])) if accepted.any() else None,
        "nonfood_false_accepts": int(np.sum(accepted & nonfood)), "nonfood_validation_count": int(nonfood.sum()),
        "confusion_matrix_true_rows_predicted_columns": confusion.tolist(),
        "desktop_inference_ms_median": float(np.median(durations)),
        "desktop_inference_ms_p95": float(np.percentile(durations, 95)),
        "latency_note": "Windows CPU measurement only; does not establish Android latency or production accuracy.",
        "backbone_sha256": hashlib.sha256(original).hexdigest(), "model_sha256": hashlib.sha256(artifact).hexdigest(),
    }
    # NumPy counts must be converted for standard JSON serialization.
    for values in report["per_class_counts"].values():
        values["train"] = int(values["train"])
    manifest = {"version": 1, "model_sha256": report["model_sha256"], "input_mean": 127.5, "input_std": 127.5,
                "labels": labels, "allowed_labels": sorted(ALLOWED_PRODUCE)}
    for filename, content in [("training-report.json", report), ("produce_manifest.json", manifest), ("class_map.json", labels), ("allowed_labels.json", sorted(ALLOWED_PRODUCE))]:
        (args.output / filename).write_text(json.dumps(content, indent=2), encoding="utf-8")
    (args.output / "produce_labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    (args.output / "split_manifest.json").write_text(json.dumps({"train": [str(p) for p, _ in train], "validation": [str(p) for p, _ in validation]}, indent=2), encoding="utf-8")
    with zipfile.ZipFile(args.output / "indian_produce_android_assets.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        for filename in ["custom_indian_produce.tflite", "produce_labels.txt", "produce_manifest.json", "class_map.json", "allowed_labels.json", "training-report.json"]:
            bundle.write(args.output / filename, filename)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
