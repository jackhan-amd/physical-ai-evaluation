"""Run a bounded native policy service and CPU simulator client, then stop both."""
import argparse,json,os,socket,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--scenario',choices=['openvla-libero','pi05-libero'],required=True)
 for key in ['policy-python','simulator-python','policy-source','libero-source','checkpoint','work-root','output']:p.add_argument('--'+key,type=Path,required=True)
 p.add_argument('--startup-timeout',type=int,default=600);a=p.parse_args()
 if (a.output/'ready.json').exists():raise ValueError('Select a fresh output directory')
 a.output.mkdir(parents=True,exist_ok=True)
 with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
 policy_env=dict(os.environ);render_dir=policy_env.get('RENDER_LIB_DIR')
 if render_dir:
  policy_env['LD_LIBRARY_PATH']=os.pathsep.join(x for x in policy_env.get('LD_LIBRARY_PATH','').split(os.pathsep) if x and Path(x).resolve()!=Path(render_dir).resolve())
 policy_env.update(JAX_PLATFORMS='cpu',TORCH_COMPILE_DISABLE='1',TOKENIZERS_PARALLELISM='false')
 selected=policy_env.get('GPU_VISIBLE_DEVICES',policy_env.get('ROCR_VISIBLE_DEVICES','0'))
 policy_env.update(ROCR_VISIBLE_DEVICES=selected,HIP_VISIBLE_DEVICES='0',CUDA_VISIBLE_DEVICES='0')
 client_env=dict(os.environ);client_env.update(ROCR_VISIBLE_DEVICES='-1',HIP_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',GALLIUM_DRIVER='llvmpipe',LIBERO_CONFIG_PATH=str(a.work_root/'config/libero'))
 if render_dir:client_env['LD_LIBRARY_PATH']=render_dir+os.pathsep+client_env.get('LD_LIBRARY_PATH','')
 prefix='openvla' if a.scenario=='openvla-libero' else 'pi05'
 server=[str(a.policy_python),str(ROOT/'recipes/robotics'/a.scenario/'serving'/f'{prefix}_server.py'),'--source',str(a.policy_source),'--checkpoint',str(a.checkpoint),'--output',str(a.output),'--port',str(port)]
 client=[str(a.simulator_python),str(ROOT/'recipes/robotics'/a.scenario/'evaluation'/f'{prefix}_libero_client.py'),'--libero-source',str(a.libero_source),'--output',str(a.output),'--port',str(port)]
 if prefix=='openvla':client+=['--policy-source',str(a.policy_source),'--runtime-root',str(a.work_root)]
 else:client+=['--source',str(a.policy_source)]
 with (a.output/'server.log').open('w') as log:
  process=subprocess.Popen(server,env=policy_env,stdout=log,stderr=subprocess.STDOUT)
  try:
   deadline=time.monotonic()+a.startup_timeout
   while not (a.output/'ready.json').exists():
    if process.poll() is not None:raise RuntimeError('Policy service exited; inspect local server.log')
    if time.monotonic()>=deadline:raise TimeoutError('Policy service readiness timeout')
    time.sleep(.5)
   subprocess.run(client,env=client_env,check=True,timeout=600)
   result=json.loads((a.output/'result.json').read_text());assert result['status']=='SMOKE_PASS'
  finally:
   if process.poll() is None:process.terminate()
   try:process.wait(timeout=30)
   except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
 result['local_policy_service_stopped']=process.poll() is not None
 (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
 print('SMOKE_PASS; local policy service stopped')
if __name__=='__main__':main()
