"""Continue GPU work once the current immutable baseline run has completed."""
import time
from campaign import run,ROOT
last=ROOT/'results/pixart/search1024/svd_iter_r32+gptq'
while not (last/'nvidia-smi.txt').exists():
 print('WAIT last PixArt baseline generation',flush=True);time.sleep(5)
# Snapshot is written after the final synchronization; allow process teardown.
time.sleep(3)
run(['scripts/prepare_model.py','--model','sana'],ROOT/'artifacts/logs/sana_prepare.log')
run(['scripts/research_queue.py','weighted','--resolution',1024],ROOT/'artifacts/logs/pixart_weighted_queue.log')
