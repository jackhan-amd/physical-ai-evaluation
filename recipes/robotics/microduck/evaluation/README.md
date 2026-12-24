# Checkpoint and deployment export checks

`verify.py` compares two trusted native PPO checkpoints, checks finite actor and
critic tensors and requires a populated optimizer state. With `--onnx`, it also
checks the official export and runs a synthetic CPU reference input. This CPU
sanity check does not establish GPU inference or robot task quality.

See the [project recipe](../README.md) for commands and the acceptance boundary.
