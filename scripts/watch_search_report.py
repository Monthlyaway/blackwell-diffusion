"""Refresh a verified exploratory report when scored search runs change."""
import argparse,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,default=ROOT/'results/pixart/search1024')
p.add_argument('--output',type=Path,default=ROOT/'results/reports/pixart_search1024')
p.add_argument('--baselines',nargs='+',default=['svd_iter_r32','svd_iter_r32+gptq'])
a=p.parse_args()
seen=None
while not (ROOT/'artifacts/stop_score_watch').exists():
 paths=sorted(a.root.glob('*/metrics.json'))
 signature=tuple((str(path),path.stat().st_mtime_ns,path.stat().st_size) for path in paths)
 if signature!=seen:
  result=subprocess.run([sys.executable,str(ROOT/'scripts/report_search.py'),'--root',str(a.root),
      '--output',str(a.output),'--baselines',*a.baselines],cwd=ROOT,
      env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'))
  if result.returncode==0:seen=signature
 time.sleep(30)
