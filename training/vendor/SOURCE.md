# MediaPipe metadata schema

`metadata_schema_py_generated.py` is the unmodified generated file from
`mediapipe/tasks/metadata/metadata_schema_py_generated.py` in the official
`mediapipe==0.10.14` Python wheel, distributed under Apache License 2.0.

Source: https://github.com/google-ai-edge/mediapipe/tree/v0.10.14/mediapipe/tasks/metadata

Only the generated schema is needed to embed TFLite metadata. Bundling this file
avoids installing MediaPipe's unrelated native vision and audio dependencies in
the TensorFlow training environment. FlatBuffers is supplied by TensorFlow.
