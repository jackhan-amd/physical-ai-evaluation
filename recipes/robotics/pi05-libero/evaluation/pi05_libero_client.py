"""Replay the native OpenPI/LIBERO observation, action queue and feedback protocol."""
import argparse,hashlib,json,os,sys
from pathlib import Path
p=argparse.ArgumentParser()
for key in ['source','libero-source','output']:p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--port',type=int,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
for device_variable in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES']:os.environ[device_variable]='-1'
sys.path[:0]=[str(a.source),str(a.source/'packages/openpi-client/src'),str(a.libero_source)]
import numpy as np
np.float=float;np.int=int;np.bool=np.bool_
from examples.libero.main import _get_libero_env,_quat2axisangle
from openpi_client import image_tools
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from libero.libero import benchmark
from PIL import Image
np.random.seed(7);suite=benchmark.get_benchmark_dict()['libero_spatial']();task=suite.get_task(0)
env,description=_get_libero_env(task,256,7);client=WebsocketClientPolicy('127.0.0.1',a.port)
frames=[];hashes=[];changes=[];done=False
try:
 env.reset();obs=env.set_init_state(suite.get_task_init_states(0)[0])
 for _ in range(10):obs,_,_,_=env.step([0.,0.,0.,0.,0.,0.,-1.])
 for replan in range(3):
  image=np.ascontiguousarray(obs['agentview_image'][::-1,::-1]);wrist=np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1,::-1])
  image=image_tools.convert_to_uint8(image_tools.resize_with_pad(image,224,224));wrist=image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist,224,224))
  payload={'observation/image':image,'observation/wrist_image':wrist,'observation/state':np.concatenate([obs['robot0_eef_pos'],_quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]),'prompt':description}
  hashes.append(hashlib.sha256(image.tobytes()+payload['observation/state'].tobytes()).hexdigest())
  result=client.infer(payload);chunk=np.asarray(result['actions']);assert chunk.shape==(10,7) and np.isfinite(chunk).all()
  for action in chunk[:5]:
   frames.append(image.copy());previous=np.concatenate([obs['robot0_eef_pos'],obs['robot0_gripper_qpos']]).copy()
   obs,_,done,_=env.step(action.tolist());state=np.concatenate([obs['robot0_eef_pos'],obs['robot0_gripper_qpos']]);assert np.isfinite(state).all()
   changes.append(float(np.max(np.abs(previous-state))));image=np.ascontiguousarray(obs['agentview_image'][::-1,::-1])
   image=image_tools.convert_to_uint8(image_tools.resize_with_pad(image,224,224))
  print('NATIVE_REPLAN_FEEDBACK',replan+1,flush=True)
 assert len(set(hashes))==3 and max(changes)>1e-7
 Image.fromarray(frames[0]).save(a.output/'observation-start.png');Image.fromarray(image).save(a.output/'observation-end.png')
 import imageio.v2 as imageio
 imageio.mimsave(a.output/'rollout.mp4',frames+[image],fps=10)
 ready=json.loads((a.output/'ready.json').read_text());assert ready['strict_checkpoint_load'] and ready['parameters_on_gpu']
 record=dict(status='SMOKE_PASS',category='action_simulator',pair='pi0.5 + LIBERO',device_family='AMD Instinct',policy_backend='ROCm',strict_checkpoint_load=True,parameters_on_gpu=True,physics_backend='MuJoCo CPU',render_backend='OSMesa CPU',task_suite='libero_spatial',task_id=0,initial_state=0,task=description,seed=7,settle_steps=10,policy_replans=3,executed_steps=15,action_chunk_shape=[10,7],executed_chunk_prefix=5,denoising_steps=10,checkpoint_scope='Prior three-update native LIBERO adaptation; not a task-quality baseline',distinct_feedback_requests=3,finite_actions_states=True,max_state_change=max(changes),native_done_observed=bool(done),task_success_evaluation='NOT_RUN',performance_benchmark='NOT_RUN')
 (a.output/'result.json').write_text(json.dumps(record,indent=2)+'\n');print('SMOKE_PASS',flush=True)
finally:env.close()
