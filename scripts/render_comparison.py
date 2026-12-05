"""Fixed-manifest image contact sheet, with no quality-based example selection."""
import argparse,hashlib,json,textwrap
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--runs',type=Path,nargs='+',required=True)
 p.add_argument('--manifest',type=Path,default=Path('artifacts/data/search.json'))
 p.add_argument('--indices',type=int,nargs='+',default=[0,1,2,3,4,5])
 p.add_argument('--selection-policy',type=Path,help='Optional predeclared fixed-example policy')
 p.add_argument('--size',type=int,default=256)
 p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();rows=json.loads(a.manifest.read_text());selected=[rows[i] for i in a.indices]
 manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest()
 policy_sha256=None
 if a.selection_policy:
  policy=json.loads(a.selection_policy.read_text())
  expected=[{k:row[k] for k in ['id','filename','seed','prompt']} for row in selected]
  if policy['manifest_sha256']!=manifest_sha256 or policy['indices']!=a.indices or policy['examples']!=expected:
   raise ValueError('Fixed example selection differs from predeclared policy')
  policy_sha256=hashlib.sha256(a.selection_policy.read_bytes()).hexdigest()
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
 small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
 width=a.size*len(a.runs);rowheight=a.size+65;canvas=Image.new('RGB',(width,45+rowheight*len(selected)),'white');draw=ImageDraw.Draw(canvas)
 sources=[]
 for column,run in enumerate(a.runs):
  registry={row['filename']:row for row in json.loads((run/'manifest.json').read_text())}
  if any(registry.get(row['filename'])!=row for row in selected):
   raise ValueError('Example prompt/seed differs from run manifest')
  draw.text((column*a.size+5,6),run.name,font=font,fill='black')
  source={'run':str(run.resolve()),'config_sha256':hashlib.sha256((run/'config.json').read_bytes()).hexdigest(),'images':[]}
  for line,row in enumerate(selected):
   path=run/'images'/(row['filename']+'.png')
   with Image.open(path) as original:
    image=original.convert('RGB').resize((a.size,a.size),Image.Resampling.LANCZOS)
   y=45+line*rowheight;canvas.paste(image,(column*a.size,y))
   prompt=' '.join(row['prompt'].split());lines=textwrap.wrap(prompt,width=max(12,int(a.size/7)))[:4]
   draw.multiline_text((column*a.size+4,y+a.size+2),'\n'.join(lines),font=small,fill='black',spacing=1)
   source['images'].append({'id':row['id'],'seed':row['seed'],'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
  sources.append(source)
 a.output.parent.mkdir(parents=True,exist_ok=True);canvas.save(a.output)
 a.output.with_suffix('.json').write_text(json.dumps({'selection':'Explicit fixed manifest indices, independent of measured scores',
  'indices':a.indices,'manifest':str(a.manifest.resolve()),'manifest_sha256':manifest_sha256,
  'selection_policy':str(a.selection_policy.resolve()) if a.selection_policy else None,'selection_policy_sha256':policy_sha256,
  'full_prompts':[{'id':row['id'],'prompt':row['prompt']} for row in selected],
  'sources':sources},indent=2))
 print(a.output)

if __name__=='__main__':main()
