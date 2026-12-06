import sys,json,re,concurrent.futures
from urllib.parse import urlencode,urljoin
import collect_library as c
R=c.ROOT
existing=json.loads((R/'catalog_official.json').read_text())+json.loads((R/'catalog_chat.json').read_text())
norm=lambda s:re.sub('[^a-z0-9]','',s.lower())
seen={norm(d['title']) for d in existing}
rows=[]
for r in c.official_index():
 if r['venue']=='NeurIPS2025' and any(w in r['title'] for w in ['Q-VDiT','AccuQuant:','PAROAttention:','VETA-DiT:']):
  rows.append(dict(r,category='diffusion_quantization_2024plus',venue_status='verified_official_proceedings'))
 if r['title'].startswith('QuantVLA:'):
  rows.append(dict(r,category='chat_related',venue_status='verified_official_proceedings'))
virtual=json.loads((R/'discovery/neurips2026_virtual.json').read_text())['url']
for u,t in c.links((R/'discovery/neurips2026_virtual.html').read_text()):
 if re.match(r'^(ReSET:|CPA:|KroQuant:|DSAQuant:|Q-ARVD:|Exact Channel Decoupling|DiRotQ:|PermuQuant:|SemanticDialect:)',t):
  rows.append(dict(title=t,venue='NeurIPS2026',landing_url=urljoin(virtual,u),evidence_url=virtual,category='chat_related' if re.match('(ReSET|CPA):',t) else 'diffusion_quantization_2024plus',venue_status='verified_official_conference_program'))
rows.append(dict(title='Post-Training Quantization on Diffusion Models',venue='CVPR2023',category='chat_foundations',venue_status='verified_official_proceedings',landing_url='https://openaccess.thecvf.com/content/CVPR2023/html/Shang_Post-Training_Quantization_on_Diffusion_Models_CVPR_2023_paper.html'))
rows.append(dict(title='AgileDP: Quantizing Diffusion Policy via Dynamic Scaling and Reweighted Distillation',venue='CoRL2026',category='chat_related',venue_status='project_and_community_list_pending_official_check',landing_url='https://kist-pier.github.io/AgileDP/',pdf_url='https://openreview.net/pdf/7704ec69dc99741ce70068b310ae45a02be2c785.pdf',evidence_url='https://jaywu109.github.io/papers/corl-2026/'))
c.save_json(R/'catalog_additions.json',[r for r in rows if norm(r['title']) not in seen])
print('ADDITIONS',len(rows),flush=True)
urls=[('https://export.arxiv.org/api/query?'+urlencode({'id_list':','.join(['2106.09685','2305.10657','2606.31132','2503.06564','2501.08180','2412.11549','2412.14628','2412.16700','2409.14307','2407.11585','2403.19140','2405.14854','2409.07756','2407.19547','2401.04585','2501.00124']),'max_results':30}),'more_missing_arxiv.xml'),('https://www.corl.org/program/accepted-papers','corl2026_official.html'),('https://ojs.aaai.org/index.php/AAAI/article/view/34039','aaai_cross_timestep.html'),('https://kist-pier.github.io/AgileDP/','agiledp_author.html')]
def one(item):
 u,label=item
 try:
  b=c.cached(u,label)
  if label.endswith('.xml'):
   entries=c.arxiv_entries(b);c.save_json(R/'discovery/more_missing_arxiv.json',entries)
   return [(e['arxiv_id'],e['title'],e['comment'],e['journal_ref'],e['doi']) for e in entries]
  if 'corl' in label:
   s=c.plain(b.decode(errors='replace'));return label,[(name,s[max(0,m.start()-150):m.end()+200]) for name in ['AgileDP','BitVLA','OpenVLA','ELASTIC','LIBERO-Plus'] if (m:=re.search(name,s,re.I))]
  return label,c.meta_values(b.decode(errors='replace')),[(t,u) for u,t in c.links(b.decode(errors='replace')) if re.search(r'pdf|arxiv|openreview',u,re.I)]
 except Exception as e:return label,str(e)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
 for result in ex.map(one,urls):print(result,flush=True)
