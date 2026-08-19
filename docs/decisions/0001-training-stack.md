# 0001: Train with PyTorch and keep inference portable

Status: accepted on 2026-08-19

## Context

Dartworld needs mature automatic differentiation, transformer layers, Hungarian
matching, GPU training, checkpointing, metrics, and a portable artifact that a
small Linux appliance can execute. Mojo 1.0 was released while the first
trainer was being created, so it was evaluated before publishing the repository.

## Decision

Use PyTorch for offline Linux training and ONNX as the initial inference
contract. Keep all dataset semantics, geometry reconstruction, metrics, and
tests independent of a serving runtime.

Evaluate Mojo/MAX as an inference backend after the first accurate checkpoint
exists, alongside ONNX Runtime and OpenVINO. Mojo is also a candidate for custom
image-processing or geometry kernels if profiling shows those operations matter.

## Evidence

- Mojo 1.0 provides a compiled systems language and hardware-agnostic GPU
  programming, but importing PyTorch through Mojo interoperability still runs
  CPython and requires the Python packages at runtime.
- Modular's stable MAX Graph tutorial trains its example model in PyTorch and
  implements the result in MAX for inference.
- The stable MAX development APIs target model serving; the PyTorch-like eager
  API is currently documented as experimental and not production-ready.
- Dartworld's primary near-term risk is model and label quality, not Python
  dispatch overhead during offline training.

## Revisit when

Reconsider native Mojo training when Modular publishes stable, production-ready
support for automatic differentiation, optimizers, distributed training,
checkpoint interoperability, and the model operations Dartworld requires. The
decision can change without changing the recorder archive contract or metrics.

## References

- [Mojo 1.0 release](https://mojolang.static.modular.com/releases/v1.0.0/)
- [Calling Python from Mojo](https://docs.modular.com/mojo/manual/python/python-from-mojo)
- [Stable MAX Graph tutorial](https://docs.modular.com/stable/max/tutorials/get-started-with-max-graph/)
- [MAX model development overview](https://docs.modular.com/stable/max/develop/)
