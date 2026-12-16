"""Check component pins, source syntax and publication boundaries without a GPU."""
import ast,hashlib,json,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 errors=[]
 pins=json.loads((ROOT/'configs/components.lock.json').read_text())
 for name,record in pins.items():
  path=ROOT/record['path']
  if not (path/'README.md').is_file():errors.append(name+': missing initialized submodule');continue
  actual=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
  if actual!=record['commit']:errors.append(name+': changed component commit')
 files=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT).decode().split('\0')
 for name in set(files)-{''}:
  p=ROOT/name
  if not p.is_file():continue
  if p.suffix in {'.pt','.pth','.safetensors','.mp4','.bundle'}:errors.append(name+': runtime payload')
  if p.name.endswith('private-runtime.json'):errors.append(name+': private run evidence')
  if p.suffix not in {'.py','.md','.json','.sh','.example'}:continue
  text=p.read_text(encoding='utf-8')
  private=r'\b(?:s[l]urm|s[b]atch|s[q]ueue|s[a]cct|t[h]era[A-Za-z0-9_-]*)\b|/(?:mnt|home)/[A-Za-z0-9]|[A-Za-z]:[\\/]Users[\\/]'
  if re.search(private,text,re.I):errors.append(name+': deployment-specific information')
  if re.search(r'M[I]300[Aa]|hf_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}',text):errors.append(name+': equipment identifier or token')
  if p.suffix=='.py':ast.parse(text,filename=name)
  if p.suffix=='.json':json.loads(text)
  if p.suffix=='.md':
   for link in re.findall(r'\]\(([^)]+)\)',text):
    target=link.split('#',1)[0]
    if not target or re.match(r'[A-Za-z][\w+.-]*:',target):continue
    if not (p.parent/target).exists():errors.append(name+': broken link '+target)
 reviewed=json.loads((ROOT/'configs/reviewed-smokes.json').read_text())
 for case,record in reviewed['cases'].items():
  hashes=record['adapter_sha256']
  if isinstance(hashes,str):hashes={record['adapter']:hashes}
  for name,expected in hashes.items():
   if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:errors.append(case+': adapter changed since accepted run: '+name)
  if record['result']['status']!='SMOKE_PASS':errors.append(case+': unaccepted result')
 for name,record in json.loads((ROOT/'assets/manifest.json').read_text()).items():
  if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=record['sha256']:errors.append(name+': capture hash changed')
 registry=json.loads((ROOT/'configs/scenarios.json').read_text())
 for group,names in registry['categories'].items():
  for name in names:
   if name not in registry['scenarios']:errors.append(group+': missing scenario '+name)
 if errors:raise SystemExit('\n'.join(errors))
 print('CHECK_PASS: fixed submodules, scenario wiring, Python syntax, document links and publication boundaries; no GPU execution.')
if __name__=='__main__':main()
