"""Bounded native OpenVLA/LIBERO action-to-observation feedback smoke."""
import argparse,copy,hashlib,json,os,random,sys,types
from pathlib import Path
p=argparse.ArgumentParser()
for key in ['policy-source','libero-source','output','runtime-root']:p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--port',type=int,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
os.environ['LIBERO_CONFIG_PATH']=str(a.runtime_root/'config/libero')
for device_variable in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES']:os.environ[device_variable]='-1'
sys.path[:0]=[str(a.policy_source),str(a.libero_source)]
import faulthandler,signal
faulthandler.enable();faulthandler.register(signal.SIGUSR1,all_threads=True);faulthandler.dump_traceback_later(180,repeat=True)
print('IMPORTING_SIMULATOR_RUNTIME',flush=True)
import numpy as np,tensorflow as tf,requests,json_numpy
np.float=float;np.int=int;np.bool=np.bool_;tf.config.set_visible_devices([],'GPU');np.random.seed(7);json_numpy.patch()
# Execute the selected publisher function bodies without importing unrelated
# training datasets through the prismatic package initializer.
import ast,os,time
from PIL import Image
from libero.libero import benchmark,get_libero_path
from libero.libero.envs import OffScreenRenderEnv
native_globals=dict(np=np,tf=tf,Image=Image,os=os,time=time,get_libero_path=get_libero_path,OffScreenRenderEnv=OffScreenRenderEnv)
def select_functions(relative,names):
 file=a.policy_source/relative;tree=ast.parse(file.read_text())
 nodes=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef)) and x.name in names]
 assert {x.name for x in nodes}==set(names)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(file),'exec'),native_globals)
select_functions('experiments/robot/robot_utils.py',['normalize_gripper_action','invert_gripper_action'])
select_functions('experiments/robot/libero/libero_utils.py',['get_libero_env','get_libero_image','resize_image'])
normalize_gripper_action=native_globals['normalize_gripper_action'];invert_gripper_action=native_globals['invert_gripper_action']
get_libero_env=native_globals['get_libero_env'];get_libero_image=native_globals['get_libero_image']
suite=benchmark.get_benchmark_dict()['libero_spatial']();task=suite.get_task(0)
env,description=get_libero_env(task,'openvla',resolution=256)
try:
 env.reset();obs=env.set_init_state(suite.get_task_init_states(0)[0])
 for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
 frames=[];steps=[]
 for index in range(3):
  image=get_libero_image(obs,224);frames.append(image.copy());previous=np.concatenate([obs['robot0_eef_pos'],obs['robot0_gripper_qpos']]).copy()
  response=requests.post(f'http://127.0.0.1:{a.port}/act',json=dict(encoded=json_numpy.dumps(dict(image=image,instruction=description,unnorm_key='libero_spatial_no_noops'))),timeout=180);response.raise_for_status();action=np.asarray(json_numpy.loads(response.json()))
  assert action.shape==(7,) and np.isfinite(action).all()
  executed=invert_gripper_action(normalize_gripper_action(action.copy(),binarize=True))
  obs,reward,done,meta=env.step(executed.tolist());state=np.concatenate([obs['robot0_eef_pos'],obs['robot0_gripper_qpos']])
  assert np.isfinite(state).all() and np.isfinite(obs['agentview_image']).all()
  steps.append(dict(index=index,raw_action=action.tolist(),executed_action=executed.tolist(),state_change=float(np.max(np.abs(state-previous))),native_done=bool(done)))
  print('ACTION_OBSERVATION_FEEDBACK',index+1,flush=True)
 frames.append(get_libero_image(obs,224));audit=json.loads((a.output/'server-audit.json').read_text());assert audit['gpu_generation_calls']==3 and audit['distinct_policy_pixel_inputs']>=2
 assert max(x['state_change'] for x in steps)>1e-7
 Image.fromarray(frames[0]).save(a.output/'observation-start.png');Image.fromarray(frames[-1]).save(a.output/'observation-end.png')
 import imageio.v2 as imageio
 imageio.mimsave(a.output/'rollout.mp4',frames,fps=10)
 record=dict(status='SMOKE_PASS',category='action_simulator',pair='OpenVLA + LIBERO',device_family='AMD Instinct',policy_backend='ROCm',physics_backend='MuJoCo CPU',render_backend='OSMesa CPU',task_suite='libero_spatial',task_id=0,initial_state=0,task=description,seed=7,environment_seed=0,settle_steps=10,policy_steps=3,checkpoint_scope='Full merged checkpoint from prior three-update native LIBERO adaptation; not a task-quality baseline',normalization_key='libero_spatial_no_noops',center_crop=False,attention='eager',precision='bfloat16',strict_loading_info=audit['strict_loading_info'],generated_new_tokens=audit['generated_new_tokens'],gpu_generation_calls=audit['gpu_generation_calls'],distinct_policy_pixel_inputs=audit['distinct_policy_pixel_inputs'],feedback_observations_new=True,actions_finite=True,state_changes=[x['state_change'] for x in steps],native_done_observed=any(x['native_done'] for x in steps),task_success_evaluation='NOT_RUN',performance_benchmark='NOT_RUN')
 (a.output/'result.json').write_text(json.dumps(record,indent=2)+'\n')
 print('SMOKE_PASS',flush=True)
finally:env.close()
