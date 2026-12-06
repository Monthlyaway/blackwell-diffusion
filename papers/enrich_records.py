import json,re
import collect_library as c
R=c.ROOT
norm=lambda s:re.sub('[^a-z0-9]','',s.lower())
index=json.loads((R/'discovery/official_index.json').read_text())
for path in (R/'records').glob('*.json'):
 d=json.loads(path.read_text());title=d['title'];n=norm(title)
 if n.startswith('arcquant'):d.update(venue='ACL2026',venue_status='verified_official_proceedings',evidence_url='https://aclanthology.org/2026.acl-long.388/')
 if n.startswith('openvla'):d.update(venue='CoRL2024 (PMLR 2025)',venue_status='verified_official_proceedings',evidence_url='https://proceedings.mlr.press/v270/kim25c.html')
 if n.startswith('actquant'):d.update(venue='NeurIPS2026',venue_status='verified_official_conference_program',evidence_url='https://neurips.cc/virtual/2026/poster/155159')
 if n.startswith('sageattention3'):
  other=next(r for r in index if r['title'].startswith('SageAttention3:'));d.update(venue=other['venue'],venue_status='verified_official_proceedings',evidence_url=other['landing_url'])
 if n.startswith('liberoplus'):
  other=next(r for r in index if r['title'].startswith('LIBERO-Plus:'));d.update(venue=other['venue'],venue_status='verified_official_proceedings_title_changed',evidence_url=other['landing_url'],published_title=other['title'])
 e=d.get('arxiv',d.get('arxiv_metadata',{}));x=e.get('crossref_match',{});container=' '.join(x.get('container',[]));year=str(x.get('published',{}).get('date-parts',[['']])[0][0])
 if x.get('score',0)>.93:
  if 'AAAI' in container:d.update(venue='AAAI'+year,venue_status='verified_publisher_doi_metadata',evidence_url=x['url'],category='diffusion_quantization_2024plus')
  elif 'Multimedia' in container:d.update(venue='ACM MM'+year,venue_status='verified_publisher_doi_metadata',evidence_url=x['url'],category='diffusion_quantization_2024plus')
  elif 'Pattern Analysis' in container:d.update(venue='TPAMI'+year,venue_status='verified_publisher_doi_metadata',evidence_url=x['url'])
  elif 'Image Processing' in container:d.update(venue='TIP'+year,venue_status='verified_publisher_doi_metadata',evidence_url=x['url'])
  elif 'Winter Conference' in container:d.update(venue=('WACVW' if 'Workshops' in container else 'WACV')+year,venue_status='verified_publisher_doi_metadata',evidence_url=x['url'])
  elif 'Neural Information' in container:d.update(venue='NeurIPS'+year,venue_status='verified_publisher_doi_metadata',evidence_url=x['url'])
 if n.startswith('dilatequant') and x.get('score',0)>.7:
  d.update(venue='ACM MM2025',venue_status='publisher_title_match_needs_author_check',venue_claim='ArXiv authors report ACM MM 2025; DOI title is expanded.',evidence_url=x['url'],published_title=x['title'][0])
 if any(w in n for w in ['modulateddiffusion','subsecondmoleculardocking']):d['scope_note']='相邻方向：量化或离散表示用于扩散生成；不保证与通用 W4A4 DiT 压缩直接可比。'
 if d.get('status')=='failed':
  if n.startswith('cpa'):d['availability_note']='官方 NeurIPS 2026 页面已确认录用；截至归档时页面无 PDF/arXiv/OpenReview 链接，arXiv 与公开搜索未找到匹配稿件。'
  elif n.startswith('agiledp'):d['availability_note']='作者项目页与 CoRL 社区列表有 OpenReview 链接；两种 PDF URL、API、代理及直连均返回 403/浏览器验证，作者 GitHub 未发现 PDF。'
  else:d['availability_note']='已找到官方会议页面，正在核对作者公开代码仓库中的论文链接。'
 c.save_json(path,d)
