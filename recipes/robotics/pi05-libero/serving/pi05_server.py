"""Serve the native pi0.5 LIBERO policy for bounded environment feedback checks."""
import argparse,dataclasses,json,sys
from pathlib import Path
p=argparse.ArgumentParser()
for key in ['source','checkpoint','output']:p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--port',type=int,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(a.source/'src'),str(a.source/'packages/openpi-client/src')]
import faulthandler
faulthandler.enable();faulthandler.dump_traceback_later(180,repeat=True)
print('IMPORTING_NATIVE_POLICY',flush=True)
import numpy as np,torch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.training import config
from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
assert torch.version.hip and torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name
torch.manual_seed(7);np.random.seed(7);torch.backends.cuda.preferred_blas_library('cublas')
calls=[];native=PI0Pytorch.sample_actions
def sampled(self,*args,**kwargs):
 assert all(v.device.type=='cuda' for v in self.parameters())
 result=native(self,*args,**kwargs);assert result.device.type=='cuda' and torch.isfinite(result).all();calls.append(True);return result
PI0Pytorch.sample_actions=sampled
cfg=config.get_config('pi05_libero');cfg=dataclasses.replace(cfg,model=dataclasses.replace(cfg.model,dtype='float32',pytorch_compile_mode=None))
import safetensors.torch
native_load=safetensors.torch.load_model;checked=[]
def checked_load(*args,**kwargs):
 missing,unexpected=native_load(*args,**kwargs);assert not missing and not unexpected;checked.append(True);return missing,unexpected
safetensors.torch.load_model=checked_load
policy=policy_config.create_trained_policy(cfg,a.checkpoint,sample_kwargs=dict(num_steps=10),pytorch_device='cuda')
safetensors.torch.load_model=native_load;assert checked and policy._is_pytorch_model
assert all(v.device.type=='cuda' for v in policy._model.parameters())
class AuditedPolicy:
 def infer(self,obs):
  before=len(calls);out=policy.infer(obs);assert len(calls)>before
  assert np.asarray(out['actions']).shape==(10,7) and np.isfinite(out['actions']).all()
  return out
(a.output/'private-runtime.json').write_text(json.dumps(dict(device=props.name,architecture=props.gcnArchName,torch=torch.__version__,hip=torch.version.hip,checkpoint=str(a.checkpoint)),indent=2))
(a.output/'ready.json').write_text(json.dumps(dict(device_family='AMD Instinct',policy_backend='ROCm',native_config='pi05_libero',denoising_steps=10,strict_checkpoint_load=True,parameters_on_gpu=True)))
print('NATIVE_POLICY_SERVER_READY',flush=True)
WebsocketPolicyServer(AuditedPolicy(),host='127.0.0.1',port=a.port,metadata=dict(device_family='AMD Instinct')).serve_forever()
