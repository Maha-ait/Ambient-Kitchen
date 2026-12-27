"""Trainable Keras reconstruction of Google's pinned FP32 EfficientNet-Lite0.

The historical TF-Hub Lite0 feature-vector is TF1 format and rejects Keras
trainable=True. This adapter imports the equivalent deployed convolution weights
(including folded batch normalization), rather than silently training only a head.
Only the exact, SHA-pinned official graph is accepted; this is not a general
TFLite importer. Parity and a gradient update must pass before dataset training.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

BASE_SHA256 = "7276a936443685daae8612fc3cb9370247cb1f4966286cd95e02c44e1183f0dd"


def build_backbone(path: Path):
    import numpy as np
    import tensorflow as tf
    from tensorflow.lite.python import schema_py_generated as schema

    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != BASE_SHA256:
        raise ValueError("Expected the pinned official EfficientNet-Lite0 FP32 model")
    model = schema.Model.GetRootAsModel(data, 0)
    graph = model.Subgraphs(0)
    layers = tf.keras.layers
    source_input = int(graph.Inputs(0))
    inputs = layers.Input((224, 224, 3), name="normalized_rgb")
    # Android (RGB-127.5)/127.5 -> official Lite0 (RGB-127)/128.
    nodes = {source_input: layers.Rescaling(127.5 / 128.0, .5 / 128.0, name="normalization_bridge")(inputs)}
    output = None

    def constant(index):
        tensor = graph.Tensors(index)
        if tensor.Type() != schema.TensorType.FLOAT32:
            raise ValueError("Unexpected constant dtype")
        raw = model.Buffers(tensor.Buffer()).DataAsNumpy()
        return np.frombuffer(raw.tobytes(), dtype="<f4").reshape(tensor.ShapeAsNumpy())

    def activation(x, kind, name):
        if kind == schema.ActivationFunctionType.NONE:
            return x
        if kind == schema.ActivationFunctionType.RELU6:
            return layers.ReLU(max_value=6.0, name=name)(x)
        raise ValueError(f"Unsupported fused activation {kind}")

    for number in range(graph.OperatorsLength()):
        op = graph.Operators(number)
        opcode = model.OperatorCodes(op.OpcodeIndex())
        code = max(opcode.BuiltinCode(), opcode.DeprecatedBuiltinCode())
        indices = [int(i) for i in op.InputsAsNumpy()]
        name = f"lite_op_{number}"
        options = op.BuiltinOptions()
        if code == schema.BuiltinOperator.FULLY_CONNECTED:
            output = nodes[indices[0]]
            break  # Replace the ImageNet classifier; retain its 1280-D backbone.
        if code in (schema.BuiltinOperator.CONV_2D, schema.BuiltinOperator.DEPTHWISE_CONV_2D):
            depthwise = code == schema.BuiltinOperator.DEPTHWISE_CONV_2D
            cfg = schema.DepthwiseConv2DOptions() if depthwise else schema.Conv2DOptions()
            cfg.Init(options.Bytes, options.Pos)
            kernel, bias = constant(indices[1]), constant(indices[2])
            padding = "same" if cfg.Padding() == schema.Padding.SAME else "valid"
            kwargs = {"kernel_size": tuple(kernel.shape[1:3]), "strides": (cfg.StrideH(), cfg.StrideW()),
                      "padding": padding, "use_bias": True, "name": name,
                      "dilation_rate": (cfg.DilationHFactor(), cfg.DilationWFactor())}
            if depthwise:
                if cfg.DepthMultiplier() != 1:
                    raise ValueError("Unexpected depth multiplier")
                layer = layers.DepthwiseConv2D(depth_multiplier=1, depthwise_initializer="zeros", **kwargs)
                kernel = kernel.transpose(1, 2, 3, 0)
            else:
                layer = layers.Conv2D(filters=kernel.shape[0], kernel_initializer="zeros", **kwargs)
                kernel = kernel.transpose(1, 2, 3, 0)
            x = layer(nodes[indices[0]])
            layer.set_weights([kernel, bias])
            x = activation(x, cfg.FusedActivationFunction(), name + "_relu6")
        elif code == schema.BuiltinOperator.ADD:
            cfg = schema.AddOptions()
            cfg.Init(options.Bytes, options.Pos)
            x = layers.Add(name=name)([nodes[i] for i in indices])
            x = activation(x, cfg.FusedActivationFunction(), name + "_relu6")
        elif code == schema.BuiltinOperator.AVERAGE_POOL_2D:
            cfg = schema.Pool2DOptions()
            cfg.Init(options.Bytes, options.Pos)
            x = layers.AveragePooling2D((cfg.FilterHeight(), cfg.FilterWidth()),
                strides=(cfg.StrideH(), cfg.StrideW()),
                padding="same" if cfg.Padding() == schema.Padding.SAME else "valid", name=name)(nodes[indices[0]])
            x = activation(x, cfg.FusedActivationFunction(), name + "_relu6")
        elif code == schema.BuiltinOperator.RESHAPE:
            x = layers.Flatten(name=name)(nodes[indices[0]])
        else:
            raise ValueError(f"Unexpected operator {code}; refusing an approximate import")
        if op.OutputsLength() != 1:
            raise ValueError("Unexpected multi-output operator")
        nodes[int(op.Outputs(0))] = x
    if output is None or tuple(output.shape[1:]) != (1280,):
        raise ValueError("Unexpected backbone output")
    return tf.keras.Model(inputs, output, name="efficientnet_lite0_fused_backbone")


def verify_backbone(backbone, source: Path, sample):
    """Compare real-image features against the original LiteRT execution graph."""
    import numpy as np
    import tensorflow as tf
    from tensorflow.lite.python import schema_py_generated as schema

    model = schema.Model.GetRootAsModel(source.read_bytes(), 0)
    graph = model.Subgraphs(0)
    fc_input = None
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex())
        if max(code.BuiltinCode(), code.DeprecatedBuiltinCode()) == schema.BuiltinOperator.FULLY_CONNECTED:
            fc_input = op.Inputs(0)
            break
    runtime = tf.lite.Interpreter(model_path=str(source), experimental_preserve_all_tensors=True, num_threads=2)
    runtime.allocate_tensors()
    runtime.set_tensor(runtime.get_input_details()[0]["index"], sample * (127.5 / 128.0) + .5 / 128.0)
    runtime.invoke()
    expected = runtime.get_tensor(fc_input)
    actual = backbone(sample, training=False).numpy()
    np.testing.assert_allclose(actual, expected, atol=.002, rtol=.002)
    return float(np.max(np.abs(actual - expected)))
