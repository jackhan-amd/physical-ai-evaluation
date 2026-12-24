# Native PPO training check

[The project recipe](../README.md) records the supplied task and tested settings.
`run_rocm.py` selects ROCm Torch's rocBLAS GPU backend, then invokes the native
Python entry point passed as its first argument. It does not replace the learner,
environment, rewards or optimizer. Torch retains the `cublas` API name on HIP.
