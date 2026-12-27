"""Export FP16 weights with FLOAT32 I/O, embedded labels, and Android manifest."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import zipfile

from produce_catalog import TARGET_LABELS


def metadata_schema():
    try:
        import metadata_schema_py_generated as metadata
        return metadata
    except ImportError:
        vendored = Path(__file__).with_name("vendor") / "metadata_schema_py_generated.py"
        if vendored.exists():
            module_spec = importlib.util.spec_from_file_location("produce_metadata_schema", vendored)
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
            return module
        # Load just the generated schema, avoiding MediaPipe's unrelated GPU/tasks imports.
        spec = importlib.util.find_spec("mediapipe")
        if spec is None:
            raise RuntimeError("Install mediapipe==0.10.14, or put its metadata_schema_py_generated.py on PYTHONPATH")
        path = Path(spec.origin).parent / "tasks/metadata/metadata_schema_py_generated.py"
        module_spec = importlib.util.spec_from_file_location("produce_metadata_schema", path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        return module


def export_model(core, source: Path, labels: list[str], destination: Path,
                 allow_partial: bool = False):
    import flatbuffers
    import numpy as np
    import tensorflow as tf
    from tensorflow.lite.python import schema_py_generated as schema

    allowed = set(labels) & TARGET_LABELS
    valid = TARGET_LABELS | {"unknown_non_food"}
    if (not labels or len(labels) != len(set(labels)) or not set(labels) <= valid
            or not allowed or "unknown_non_food" not in labels):
        raise ValueError("Export requires unique approved labels, produce classes, and unknown_non_food")
    if not allow_partial and set(labels) != valid:
        raise ValueError("Full release requires all 71 produce labels and the blocked non-food class")
    core.trainable = False
    converter = tf.lite.TFLiteConverter.from_keras_model(core)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converted = converter.convert()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(converted, 0))
    original = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source.read_bytes(), 0))
    source_md = next(x for x in original.metadata if x.name == b"TFLITE_METADATA")
    metadata = metadata_schema()
    md = metadata.ModelMetadataT.InitFromObj(metadata.ModelMetadata.GetRootAsModelMetadata(
        bytes(original.buffers[source_md.buffer].data), 0))
    md.name, md.version = "Indian produce EfficientNet-Lite0", "expanded-development-1"
    md.author = "Offline Retail Scanner project; backbone by TensorFlow"
    md.description = "Trained EfficientNet-Lite0 produce/non-food classifier. See training-report.json for evaluation results and limitations."
    md.license = "Backbone Apache-2.0; image licenses and attribution are recorded in dataset provenance."
    input_md = md.subgraphMetadata[0].inputTensorMetadata[0]
    input_md.description = "FLOAT32 RGB [1,224,224,3], (channel-127.5)/127.5"
    input_md.processUnits[0].options.mean = [127.5]
    input_md.processUnits[0].options.std = [127.5]
    input_md.stats.min, input_md.stats.max = [-1.0], [1.0]
    output_md = md.subgraphMetadata[0].outputTensorMetadata[0]
    output_md.name, output_md.description = "produce_probabilities", "Softmax probabilities in produce_labels.txt order."
    label_file = metadata.AssociatedFileT()
    label_file.name = "produce_labels.txt"
    label_file.description = "Exact output-index order; unknown_non_food is blocked."
    label_file.type = metadata.AssociatedFileType.TENSOR_AXIS_LABELS
    output_md.associatedFiles = [label_file]
    builder = flatbuffers.Builder(4096)
    builder.Finish(md.Pack(builder), file_identifier=b"M001")
    buffer = schema.BufferT()
    buffer.data = np.frombuffer(bytes(builder.Output()), np.uint8)
    model.buffers.append(buffer)
    entry = schema.MetadataT()
    entry.name, entry.buffer = b"TFLITE_METADATA", len(model.buffers) - 1
    model.metadata = [x for x in model.metadata or [] if x.name != b"TFLITE_METADATA"] + [entry]
    builder = flatbuffers.Builder(10_000_000)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    archive = io.BytesIO(bytes(builder.Output()))
    with zipfile.ZipFile(archive, "a", zipfile.ZIP_STORED) as zipped:
        zipped.writestr("produce_labels.txt", "\n".join(labels) + "\n")
    artifact = archive.getvalue()
    # The desktop export check uses built-in CPU kernels. Delegates and handset
    # timing are validated separately on Android, not inferred from this host.
    runtime = tf.lite.Interpreter(model_content=artifact, num_threads=2,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    runtime.allocate_tensors()
    input_info, output_info = runtime.get_input_details()[0], runtime.get_output_details()[0]
    if list(input_info["shape"]) != [1, 224, 224, 3] or list(output_info["shape"]) != [1, len(labels)]:
        raise ValueError("Export shape does not match Android contract")
    if input_info["dtype"] != np.float32 or output_info["dtype"] != np.float32:
        raise ValueError("Expected FLOAT32 I/O")
    if not any(t["dtype"] == np.float16 for t in runtime.get_tensor_details()):
        raise ValueError("Export did not contain FP16 weights")
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {"version": 1, "model_sha256": hashlib.sha256(artifact).hexdigest(),
                "input_mean": 127.5, "input_std": 127.5,
                "labels": labels, "allowed_labels": sorted(allowed),
                "partial_catalogue": allow_partial,
                "catalogue_class_count": len(TARGET_LABELS)}
    (destination / "custom_indian_produce.tflite").write_bytes(artifact)
    (destination / "produce_labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    for name, value in [("produce_manifest.json", manifest), ("class_map.json", labels),
                        ("allowed_labels.json", sorted(allowed))]:
        (destination / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
    return runtime, manifest
