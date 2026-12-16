"""Run the publisher's native OpenVLA REST handler in an isolated GPU process."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
p=argparse.ArgumentParser()
for key in ['source','checkpoint','output']:p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--port',type=int,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
import faulthandler
faulthandler.enable();faulthandler.dump_traceback_later(180,repeat=True)
import torch
assert torch.version.hip and torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0);assert 'Instinct' in props.name
torch.manual_seed(7);torch.backends.cuda.preferred_blas_library('cublas')
file=a.source/'vla-scripts/deploy.py';spec=importlib.util.spec_from_file_location('native_openvla_rest',file);native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
server=native.OpenVLAServer.__new__(native.OpenVLAServer);server.openvla_path=str(a.checkpoint);server.attn_implementation='eager';server.device=torch.device('cuda:0')
processor=native.AutoProcessor.from_pretrained(a.checkpoint,trust_remote_code=True)
class MaskAlignedProcessor:
 def __call__(self,*args,**kwargs):
  batch=processor(*args,**kwargs);ids=batch['input_ids']
  if not torch.all(ids[:,-1]==29871):
   batch['input_ids']=torch.cat([ids,ids.new_full((ids.shape[0],1),29871)],1)
   mask=batch['attention_mask'];batch['attention_mask']=torch.cat([mask,mask.new_ones((mask.shape[0],1))],1)
  return batch
server.processor=MaskAlignedProcessor()
print('LOADING_NATIVE_CHECKPOINT',flush=True)
model,info=native.AutoModelForVision2Seq.from_pretrained(a.checkpoint,attn_implementation='eager',torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,trust_remote_code=True,output_loading_info=True)
assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
server.vla=model.to('cuda').eval();assert all(v.device.type=='cuda' for v in model.parameters())
model.norm_stats=json.loads((a.checkpoint/'dataset_statistics.json').read_text());assert 'libero_spatial_no_noops' in model.norm_stats
original=model.generate;pixel_hashes=[];generated_counts=[]
def generated(*args,**kwargs):
 assert kwargs['pixel_values'].device.type=='cuda'
 ids=original(*args,**kwargs);assert ids.device.type=='cuda'
 input_ids=kwargs.get('input_ids',args[0] if args else None);count=int(ids.shape[-1]-input_ids.shape[-1]);assert count==7,count;generated_counts.append(count)
 pixel_hashes.append(hashlib.sha256(kwargs['pixel_values'].detach().float().cpu().numpy().tobytes()).hexdigest())
 (a.output/'server-audit.json').write_text(json.dumps(dict(device_family='AMD Instinct',gpu_generation_calls=len(pixel_hashes),distinct_policy_pixel_inputs=len(set(pixel_hashes)),generated_new_tokens=generated_counts,strict_loading_info=info)))
 return ids
model.generate=generated
(a.output/'private-runtime.json').write_text(json.dumps(dict(device=props.name,architecture=props.gcnArchName,torch=torch.__version__,hip=torch.version.hip,checkpoint=str(a.checkpoint)),indent=2))
(a.output/'ready.json').write_text(json.dumps(dict(device_family='AMD Instinct',normalization_key='libero_spatial_no_noops')))
print('NATIVE_POLICY_SERVER_READY',flush=True);server.run(host='127.0.0.1',port=a.port)
