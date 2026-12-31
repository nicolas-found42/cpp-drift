"""Generate the weight-free Core ML rollout graph. Run with coremltools 9 on macOS."""
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types


def tensor(*shape):
    return mb.TensorSpec(shape=shape, dtype=types.fp16)


@mb.program(input_specs=[tensor(2048, 256), tensor(384, 256), tensor(384),
                         tensor(256, 384), tensor(256), tensor(16, 256)],
            opset_version=ct.target.macOS15)
def actor(obs, w1, b1, w2, b2, w3):
    h1 = mb.tanh(x=mb.add(x=mb.matmul(x=obs, y=w1, transpose_y=True), y=b1))
    h2 = mb.tanh(x=mb.add(x=mb.matmul(x=h1, y=w2, transpose_y=True), y=b2))
    # The sampler adds b3 in FP32 and reads only the first ten columns.
    return mb.cast(x=mb.matmul(x=h2, y=w3, transpose_y=True), dtype="fp32", name="logits")


if __name__ == "__main__":
    model = ct.convert(actor, minimum_deployment_target=ct.target.macOS15,
                       compute_units=ct.ComputeUnit.CPU_AND_NE)
    package = Path(__file__).with_name("rollout.mlpackage")
    model.save(str(package))
    # Core ML references the empty weights directory in its manifest.
    (package / "Data/com.apple.CoreML/weights/.gitkeep").touch()
