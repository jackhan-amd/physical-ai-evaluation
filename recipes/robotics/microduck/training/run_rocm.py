import runpy,sys,torch
assert torch.version.hip and torch.cuda.is_available()
torch.backends.cuda.preferred_blas_library('cublas')
print('GPU_BLAS=rocBLAS (Torch cublas API on HIP)',flush=True)
script=sys.argv.pop(1);runpy.run_path(script,run_name='__main__')
