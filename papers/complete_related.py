import json,re,concurrent.futures,difflib
from urllib.parse import urlencode
import collect_library as c
R=c.ROOT
entries=json.loads((R/'discovery/more_missing_arxiv.json').read_text())
extras=[dict(title='Optimizing Quantized Diffusion Models via Distillation with Cross-Timestep Error Correction',arxiv_id='',comment='',journal_ref='',doi='')]
norm=lambda s:re.sub('[^a-z0-9]','',s.lower())
def lookup(e):
 title=e['title'];u='https://api.crossref.org/works?'+urlencode({'query.title':title,'rows':3})
 try:
  j=json.loads(c.cached(u,'crossref_'+c.slug(title)+'.raw'))
  items=j['message']['items'];best=max(items,key=lambda d:difflib.SequenceMatcher(None,norm(title),norm(' '.join(d.get('title',[])))).ratio())
  score=difflib.SequenceMatcher(None,norm(title),norm(' '.join(best.get('title',[])))).ratio()
  e['crossref_match']={'score':score,'title':best.get('title'),'container':best.get('container-title'),'published':best.get('published'),'doi':best.get('DOI'),'url':best.get('URL'),'links':best.get('link',[]),'evidence_url':u}
  print(e['arxiv_id'],title,e['crossref_match'],flush=True)
 except Exception as ex:e['crossref_error']=str(ex);print('CROSSREF_ERROR',title,str(ex),flush=True)
 return e
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:enriched=list(ex.map(lookup,entries+extras))
c.save_json(R/'discovery/related_enriched.json',enriched)
rows=[]
for e in enriched:
 if not e['arxiv_id']:continue
 aid=e['arxiv_id'];old=aid[:2]<'24';category='chat_foundations' if old else ('chat_related' if aid.startswith('2606.31132') else 'additional_related')
 r=dict(id=c.slug(e['title'])+'_'+aid.replace('.','_'),title=e['title'],venue='arXiv',category=category,venue_status='preprint_or_unverified',landing_url='https://arxiv.org/abs/'+aid,pdf_url='https://arxiv.org/pdf/'+aid,arxiv=e)
 x=e.get('crossref_match',{});container=' '.join(x.get('container',[]))
 if x.get('score',0)>.93 and re.search(r'(AAAI|Multimedia|Pattern Analysis|Winter Conference|Neural Information|International Conference)',container,re.I):
  r.update(venue=container+' '+str(x.get('published',{}).get('date-parts',[['']])[0][0]),venue_status='verified_publisher_doi_metadata',evidence_url=x['url'])
 elif e['comment'] or e['journal_ref']:
  r['venue_claim']=e['comment']+' '+e['journal_ref'];r['venue_status']='author_reported_or_preprint'
 rows.append(r)
c.save_json(R/'catalog_related.json',rows)
