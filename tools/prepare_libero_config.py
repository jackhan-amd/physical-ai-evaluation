"""Write runtime-only LIBERO paths and optionally check the supplied headless task."""
import argparse,os
from pathlib import Path
p=argparse.ArgumentParser()
for key in ['source','work-root','data-root']:p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--probe',action='store_true');a=p.parse_args()
import yaml
base=(a.source/'libero/libero').resolve();cfg=a.work_root/'config/libero';cfg.mkdir(parents=True,exist_ok=True);a.data_root.mkdir(parents=True,exist_ok=True)
for name in ['bddl_files','init_files','assets']:assert (base/name).is_dir(),name
file=cfg/'config.yaml';values=dict(benchmark_root=str(base),bddl_files=str(base/'bddl_files'),init_states=str(base/'init_files'),assets=str(base/'assets'),datasets=str(a.data_root.resolve()))
if file.exists():assert yaml.safe_load(file.read_text())==values,'Existing runtime configuration differs'
else:file.write_text(yaml.safe_dump(values))
os.environ['LIBERO_CONFIG_PATH']=str(cfg.resolve())
if a.probe:
 import sys
 sys.path.insert(0,str(a.source))
 import numpy as np
 np.float=float;np.int=int;np.bool=np.bool_
 from libero.libero import benchmark
 from libero.libero.envs import OffScreenRenderEnv
 suite=benchmark.get_benchmark_dict()['libero_spatial']();task=suite.get_task(0)
 env=OffScreenRenderEnv(bddl_file_name=str(base/'bddl_files'/task.problem_folder/task.bddl_file),camera_heights=256,camera_widths=256)
 try:
  env.seed(0);env.reset();obs=env.set_init_state(suite.get_task_init_states(0)[0])
  for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
  image=obs['agentview_image'];assert image.shape==(256,256,3) and np.isfinite(image).all() and image.std()>1
  print('HEADLESS_NATIVE_TASK_PASS')
 finally:env.close()
else:print('RUNTIME_CONFIG_PREPARED')
