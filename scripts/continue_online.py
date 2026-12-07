"""Resume exact-calibration checkpoints after verified context-selection optimization."""
from campaign import run,ROOT
for stage in ('online','ranks'):
 run(['scripts/research_queue.py',stage,'--model','pixart','--resolution',1024],ROOT/f'artifacts/logs/pixart_{stage}_queue.log')
print('INITIAL SEVEN-IDEA PIXART EXPERIMENTS FINISHED; crossmodel queue continues',flush=True)
