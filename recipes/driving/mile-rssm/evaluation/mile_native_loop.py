"""Audit native MILE actor-to-RSSM latent feedback using its supplied demo fixture."""
import argparse,copy,json,os,runpy,sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--work-root',type=Path,required=True);p.add_argument('--project',type=Path,required=True)
a=p.parse_args();r=a.work_root;sys.path[:0]=[str(r/'sources/mile')]
import torch,numpy as np
assert torch.version.hip and torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0);assert 'gfx942' in props.gcnArchName
from mile.models.mile import Mile
original=Mile.observe_and_imagine
def audited(self,batch,*args,**kwargs):
 assert kwargs['predict_action'] and kwargs['future_horizon']==6
 assert all(v.device.type=='cuda' for v in self.parameters())
 actor=[];transitions=[];native_step=self.rssm.imagine_step
 def actor_hook(module,inputs,output):
  if inputs[0].ndim==2 and inputs[0].shape[0]==batch['image'].shape[0]:actor.append(dict(state=inputs[0].detach().clone(),action=output.detach().clone()))
 hook=self.policy.register_forward_hook(actor_hook)
 def step(h,s,action,*args,**kwargs):
  # Context observation also calls imagine_step; only actor-issued future calls
  # have a preceding matching two-dimensional actor output.
  is_future=bool(actor) and torch.equal(action,actor[-1]['action'])
  rng=torch.cuda.get_rng_state() if is_future else None
  result=native_step(h,s,action,*args,**kwargs)
  if is_future:transitions.append(dict(h=h.clone(),s=s.clone(),action=action.clone(),next_h=result['hidden_state'].clone(),next_s=result['sample'].clone(),rng=rng))
  return result
 self.rssm.imagine_step=step
 try:observed,future=original(self,batch,*args,**kwargs)
 finally:hook.remove();self.rssm.imagine_step=native_step
 assert len(actor)==len(transitions)==6,(len(actor),len(transitions))
 for index,(decision,transition) in enumerate(zip(actor,transitions)):
  assert torch.equal(decision['state'],torch.cat([transition['h'],transition['s']],-1))
  assert torch.equal(future['action'][:,index],decision['action'])
  assert all(v.device.type=='cuda' and torch.isfinite(v).all() for k,v in transition.items() if k!='rng')
  if index:
   previous=transitions[index-1]
   assert torch.equal(previous['next_h'],transition['h']) and torch.equal(previous['next_s'],transition['s'])
 t=transitions[0]
 with torch.random.fork_rng(devices=[0]):
  left=t['action'].clone();right=left.clone();left[:,1]=-.5;right[:,1]=.5
  torch.cuda.set_rng_state(t['rng']);v1=native_step(t['h'],t['s'],left,use_sample=True,policy=self.policy)
  torch.cuda.set_rng_state(t['rng']);v2=native_step(t['h'],t['s'],right,use_sample=True,policy=self.policy)
  delta=float((v1['sample']-v2['sample']).abs().max());assert delta>1e-6,delta
 record=dict(status='SMOKE_PASS',category='action_worldmodel',pair='MILE native actor + MILE RSSM',device_family='AMD Instinct',backend='ROCm',visible_gpus=1,steps=6,actor_action_matches_transition=True,consecutive_latent_feedback_exact=True,finite_gpu_actions_states=True,action_conditioning_probe=dict(steering=[-.5,.5],identical_initial_state_and_noise=True,max_latent_difference=delta),input='Publisher demo GIF repeated for native context, diagnostic vehicle inputs and nominal geometry',scope='Native learned latent imagination loop; no physical driving or task-success result')
 (r/'outputs/mile-loop-result.json').write_text(json.dumps(record,indent=2)+'\n')
 (r/'outputs/mile-loop-private-runtime.json').write_text(json.dumps(dict(device=props.name,architecture=props.gcnArchName,torch=torch.__version__,hip=torch.version.hip),indent=2)+'\n')
 print('NATIVE_ACTOR_RSSM_FEEDBACK_PASS',flush=True)
 return observed,future
Mile.observe_and_imagine=audited
sys.argv=['mile_smoke.py',str(r)]
runpy.run_path(str(a.project/'components/worldmodels/recipes/driving/mile/inference/mile_smoke.py'),run_name='__main__')
