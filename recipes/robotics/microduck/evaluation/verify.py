"""Check a bounded native PPO update and the official ONNX deployment export."""
import argparse,json
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('--before',type=Path,required=True);p.add_argument('--after',type=Path,required=True);p.add_argument('--onnx',type=Path);p.add_argument('--output',type=Path);args=p.parse_args()
# Only load checkpoints produced by a trusted local training run.
a=torch.load(args.before,map_location='cpu',weights_only=False);b=torch.load(args.after,map_location='cpu',weights_only=False)
keys=[k for k in b['actor_state_dict'] if k.startswith('mlp.') and k.endswith(('weight','bias'))]
changed=[k for k in keys if not torch.equal(a['actor_state_dict'][k],b['actor_state_dict'][k])]
assert changed,'Actor parameters did not change'
for group in ['actor_state_dict','critic_state_dict']:
 assert all(torch.isfinite(v).all() for v in b[group].values() if isinstance(v,torch.Tensor) and v.is_floating_point())
assert b['optimizer_state_dict']['state']
report={'status':'CHECKPOINT_UPDATE_PASS','changed_actor_parameter_tensors':changed,'iteration':b['iter'],'robot_quality_evaluated':False}
if args.onnx:
 import onnx,onnxruntime as ort,numpy as np
 onnx.checker.check_model(onnx.load(args.onnx))
 session=ort.InferenceSession(str(args.onnx),providers=['CPUExecutionProvider'])
 assert session.get_inputs()[0].shape==[1,65]
 y=session.run(None,{session.get_inputs()[0].name:np.zeros((1,65),dtype=np.float32)})[0]
 assert y.shape==(1,15) and np.isfinite(y).all()
 report['export']={'status':'ONNX_CHECK_PASS','input':[1,65],'output':[1,15],'reference_provider':'CPUExecutionProvider','input_kind':'synthetic zero observation'}
if args.output:args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report))
