"""CPU-only, resumable literature discovery and public-PDF archiving.

All output stays below papers/. This does not import the experiment environment.
"""
from __future__ import annotations
import concurrent.futures, datetime, hashlib, html, json, re, time, argparse
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlencode, urljoin, urlparse, parse_qs
from urllib.request import ProxyHandler, Request, build_opener
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
PROXY = 'http://127.0.0.1:7897'
UA = 'Mozilla/5.0 (research bibliography; public academic documents)'

def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)

def fetch(url, *, timeout=60, retries=2):
    for attempt in range(retries + 1):
        try:
            op = build_opener(ProxyHandler({'http': PROXY, 'https': PROXY}))
            with op.open(Request(url, headers={'User-Agent': UA}), timeout=timeout) as r:
                return r.read(), r.url, r.headers.get('Content-Type', '')
        except Exception:
            if attempt == retries: raise
            time.sleep(2 * (attempt + 1))

def cached(url, label):
    base = ROOT/'discovery'/label; meta = base.with_suffix('.json')
    if base.exists() and meta.exists(): return base.read_bytes()
    b, final, ctype = fetch(url)
    base.parent.mkdir(parents=True, exist_ok=True); base.write_bytes(b)
    save_json(meta, {'url': url, 'resolved_url': final, 'bytes': len(b),
        'sha256': hashlib.sha256(b).hexdigest(), 'content_type': ctype,
        'accessed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
    return b

def plain(s):
    return re.sub(r'\s+', ' ', html.unescape(re.sub('<[^>]+>', ' ', s))).strip()

class Anchors(HTMLParser):
    def __init__(self): super().__init__(); self.links=[]; self.href=None; self.parts=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a': self.href=dict(attrs).get('href'); self.parts=[]
    def handle_data(self,data):
        if self.href is not None: self.parts.append(data)
    def handle_endtag(self,tag):
        if tag=='a' and self.href is not None:
            self.links.append((self.href,plain(' '.join(self.parts)))); self.href=None

def links(s):
    p=Anchors();p.feed(s);return p.links

def official_index():
    out=[]
    for path in sorted((ROOT/'discovery').glob('*.html')):
        name=path.stem
        if not re.match(r'(cvpr|iccv|iclr|neurips|icml|eccv)',name):continue
        url=json.loads(path.with_suffix('.json').read_text())['url'];s=path.read_text()
        venue=name.upper().replace('NEURIPS','NeurIPS').replace('_MAIN','').replace('_VIRTUAL','')
        if name.startswith('icml'):
            for block in re.findall(r'<div class="paper">(.*?)</div>',s,re.S):
                t=re.search(r'<p class="title">(.*?)</p>',block,re.S)
                if not t:continue
                ll=links(block);ab=next((u for u,t in ll if t=='abs'),None)
                pdf=next((u for u,t in ll if t.lower()=='pdf'),None)
                if ab:out.append({'title':plain(t.group(1)),'venue':venue,'landing_url':urljoin(url,ab),'pdf_url':urljoin(url,pdf) if pdf else None,'evidence_url':url})
        elif name=='eccv':
            for match in re.finditer(r'<dt class="ptitle">(.*?)</dt>(.*?)(?=<dt class="ptitle">|$)',s,re.S):
                ll=links(match.group(1));extras=links(match.group(2))
                if not ll:continue
                ab,t=ll[0];year=re.search(r'eccv_(20\d\d)',ab,re.I)
                if not year or int(year.group(1))<2024:continue
                pdf=next((u for u,t in extras if t.lower()=='pdf'),None)
                out.append({'title':t,'venue':'ECCV'+year.group(1),'landing_url':urljoin(url,ab),'pdf_url':urljoin(url,pdf) if pdf else None,'evidence_url':url,'supplement_urls':[urljoin(url,u) for u,t in extras if 'supplement' in t.lower()]})
        else:
            for u,t in links(s):
                if ('_paper.html' in u or '-Abstract' in u) and len(t)>12:
                    out.append({'title':t,'venue':venue,'landing_url':urljoin(url,u),'pdf_url':None,'evidence_url':url})
    unique={d['landing_url']:d for d in out};save_json(ROOT/'discovery/official_index.json',list(unique.values()))
    return list(unique.values())

def slug(title):
    return re.sub(r'[^a-z0-9]+','_',title.lower()).strip('_')[:100]

def meta_values(s):
    class M(HTMLParser):
        def __init__(self): super().__init__();self.values={}
        def handle_starttag(self,tag,attrs):
            if tag=='meta':
                d=dict(attrs); k=d.get('name',d.get('property','')).lower()
                if k and 'content' in d:self.values.setdefault(k,[]).append(d['content'])
    p=M();p.feed(s);return p.values

def resolve(record):
    d=dict(record);page=d.get('landing_url')
    if page:
        body=cached(page,'landing_'+hashlib.sha256(page.encode()).hexdigest()[:20]+'.html').decode(errors='replace')
        m=meta_values(body); ll=[(urljoin(page,u),t) for u,t in links(body)]
        d['landing_metadata']=m
        pdfs=m.get('citation_pdf_url',[])
        if pdfs:d['pdf_url']=urljoin(page,pdfs[0])
        if not d.get('pdf_url'):
            matches=[u for u,t in ll if '.pdf' in urlparse(u).path.lower() and 'supp' not in u.lower() and t.lower() in ['pdf','paper','download pdf','download pdf (arxiv)']]
            if matches:d['pdf_url']=matches[0]
        if not d.get('pdf_url'):
            for u,t in ll:
                parsed=urlparse(u)
                if parsed.hostname in ('arxiv.org','export.arxiv.org') and re.match(r'^/(abs|pdf)/\d{4}\.\d{4,5}(v\d+)?',parsed.path):
                    d['pdf_url']='https://arxiv.org/pdf/'+parsed.path.split('/')[2];break
                if parsed.hostname=='openreview.net' and parsed.path.startswith('/pdf'):
                    d['pdf_url']=u;break
                if parsed.hostname=='openreview.net' and parsed.path=='/forum' and parse_qs(parsed.query).get('id'):
                    d['pdf_url']='https://openreview.net/pdf?'+urlencode({'id':parse_qs(parsed.query)['id'][0]});break
        d['supplement_urls']=list(dict.fromkeys(d.get('supplement_urls',[])+[u for u,t in ll if ('supplement' in t.lower() or 'supplemental' in u.lower()) and urlparse(u).path.lower().endswith('.pdf')]))
        d['resource_links']=list(dict.fromkeys(u for u,t in ll if ('github.com/' in u or '.zip' in urlparse(u).path.lower() or 'supplement' in t.lower())))
    if not d.get('pdf_url'):raise ValueError('No public PDF link found')
    return d

def archive_pdf(url, stem):
    import pymupdf
    path=ROOT/'pdf'/f'{stem}.pdf';path.parent.mkdir(exist_ok=True)
    if path.exists():b=path.read_bytes();final=url
    else:
        b,final,ctype=fetch(url,timeout=150,retries=2)
        if not b.startswith(b'%PDF-'):raise ValueError('Response is not a PDF: '+ctype)
        temp=path.with_suffix('.pdf.part');temp.write_bytes(b)
        with pymupdf.open(temp) as doc:
            if doc.page_count<1:raise ValueError('PDF has no pages')
        temp.replace(path)
    with pymupdf.open(path) as doc:
        text_path=ROOT/'text'/f'{stem}.txt';text_path.parent.mkdir(exist_ok=True)
        texts=[p.get_text(sort=True) for p in doc]
        text_path.write_text('\n\f\n'.join(texts))
        preview=ROOT/'previews'/f'{stem}_page01.png';preview.parent.mkdir(exist_ok=True)
        doc[0].get_pixmap(matrix=pymupdf.Matrix(0.8,0.8),alpha=False).save(preview)
        return {'pdf':str(path.relative_to(ROOT)),'text':str(text_path.relative_to(ROOT)),
            'preview':str(preview.relative_to(ROOT)),'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),
            'pages':doc.page_count,'pdf_metadata':doc.metadata,'first_page_excerpt':texts[0][:1800],
            'all_pages_text_extracted':True,'resolved_pdf_url':final}

def archive_record(record):
    ident=record.get('id') or slug(record['title'])+'_'+slug(record.get('venue','arxiv'))
    path=ROOT/'records'/f'{ident}.json'
    if path.exists():
        saved=json.loads(path.read_text())
        if saved.get('status')=='downloaded' and (ROOT/saved['document']['pdf']).exists():
            print('CACHED',ident,flush=True);return saved
    d=dict(record,id=ident,attempted_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    try:
        d=resolve(d);d['document']=archive_pdf(d['pdf_url'],ident);d['status']='downloaded'
        d['supplements']=[]
        for i,u in enumerate(d.get('supplement_urls',[])):
            try:d['supplements'].append({'url':u,'status':'downloaded','document':archive_pdf(u,ident+f'_supplement{i+1}')})
            except Exception as e:d['supplements'].append({'url':u,'status':'failed','error':str(e)})
        print('DOWNLOADED',ident,d['document']['pages'],'pages',flush=True)
    except Exception as e:d.update(status='failed',error=str(e));print('FAILED',ident,str(e),flush=True)
    save_json(path,d);return d

def download_catalog(catalog):
    rows=json.loads(Path(catalog).read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        result=list(ex.map(archive_record,rows))
    save_json(ROOT/'download_last_batch.json',{'catalog':str(catalog),'downloaded':sum(d['status']=='downloaded' for d in result),'failed':[d['id'] for d in result if d['status']!='downloaded']})

def arxiv_entries(body):
    ns={'a':'http://www.w3.org/2005/Atom','x':'http://arxiv.org/schemas/atom'}
    tree=ET.fromstring(body); out=[]
    for e in tree.findall('a:entry',ns):
        get=lambda tag: plain(e.findtext(tag,default='',namespaces=ns))
        out.append({'arxiv_id':get('a:id').rsplit('/',1)[-1], 'title':get('a:title'),
            'abstract':get('a:summary'),'published':get('a:published'),
            'updated':get('a:updated'),'comment':get('x:comment'),'journal_ref':get('x:journal_ref'),
            'doi':get('x:doi'),'authors':[plain(a.findtext('a:name',default='',namespaces=ns)) for a in e.findall('a:author',ns)],
            'links':[dict(x.attrib) for x in e.findall('a:link',ns)]})
    return out

def discover():
    query='(ti:quantization OR ti:quantized OR ti:quantizing OR ti:low-bit OR ti:low-precision OR ti:FP4 OR ti:4-bit) AND (ti:diffusion OR ti:DiT OR ti:DiTs OR ti:flow OR abs:"diffusion transformer") AND submittedDate:[202401010000 TO 202612062359]'
    url='https://export.arxiv.org/api/query?'+urlencode({'search_query':query,'start':0,'max_results':300,'sortBy':'submittedDate','sortOrder':'descending'})
    entries=arxiv_entries(cached(url,'arxiv_diffusion_quantization.xml'))
    save_json(ROOT/'discovery/arxiv_candidates.json',entries)
    print('ARXIV',len(entries),flush=True)
    for d in entries: print(d['arxiv_id'],d['title'],'|',d['comment'],'|',d['journal_ref'],flush=True)
    query_url='https://api.github.com/search/repositories?'+urlencode({'q':'diffusion quantization','per_page':100})
    repos=json.loads(cached(query_url,'github_repositories.raw'))
    for r in repos.get('items',[]):
        if any(w in (r['name']+' '+str(r.get('description',''))).lower() for w in ['awesome','survey','review']):
            print('SURVEY_REPO',r['full_name'],r['default_branch'],r.get('description'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--download');a=p.parse_args()
    if a.download:download_catalog(a.download)
    else:discover()
