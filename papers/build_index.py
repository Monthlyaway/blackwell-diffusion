from __future__ import annotations
import json,re,hashlib,datetime,collections,math
from pathlib import Path
import pymupdf
from PIL import Image,ImageDraw,ImageFont
import collect_library as c
R=c.ROOT
norm=lambda s:re.sub('[^a-z0-9]','',s.lower())
records=[json.loads(p.read_text()) for p in sorted((R/'records').glob('*.json'))]
byid={d['id']:d for d in records}
original=json.loads((R/'manifest.json').read_text())['documents']
oldmap={'svdquant':'svdquant','q_sched':'qsched','vidit_q':'viditq','ptq4dit':'ptq4dit','fourtune':'fourtune','deltaquant':'deltaquant'}
for d in records:d['additional_versions']=[]
for old in original:
 key=old['id'].replace('_supplement','');needle=oldmap.get(key)
 if needle:
  match=next((d for d in records if norm(d['title']).startswith(needle)),None)
  if match:match['additional_versions'].append(dict(old,kind='supplement' if 'supplement' in old['id'] else 'main'))
# Explicit aliases prevent LoRA/QLoRA and Q-DiT/Q-VDiT substring mistakes.
alias={'SQIL':'saliencyawarequantizedimitation','Geens':'hardwareaccelerationofvisionlanguageaction','QCRL':'recoveringlowbitfailures','QbD-VLA':'quantizebydoing','PTQ4DM':'posttrainingquantizationondiffusionmodels','TDQ':'temporaldynamicquantization','S2Q-VDiT':'texts2qvdit','Deformable Noise Scheduler':'absorbingquantizationerrorbydeformable','FlashRT':'flashrtpai'}
mentions=json.loads((R/'chat_mentions.json').read_text());coverage=[]
for m in mentions:
 key=alias.get(m['name'],norm(m['name']))
 matches=[d for d in records if norm(d['title']).startswith(key)]
 if m['name']=='S2Q-VDiT':matches=[d for d in records if 'salientdataandsparsetoken' in norm(d['title'])]
 if m['name'] in ['Q-DiT','Q-VDiT','SageAttention','LoRA']:
  matches=[d for d in matches if norm(d['title'].split(':')[0])==norm(m['name'])]
 if len(matches)!=1:print('COVERAGE_AMBIGUITY',m['name'],[d['title'] for d in matches],flush=True)
 d=matches[0] if len(matches)==1 else None
 coverage.append(dict(m,record_id=d['id'] if d else None,status=d['status'] if d else 'unmatched',pdf=d.get('document',{}).get('pdf') if d else None,availability_note=d.get('availability_note',d.get('error','')) if d else 'No unambiguous mapping'))
for d in records:d['chat_aliases']=[m['name'] for m in coverage if m['record_id']==d['id']]
# Consolidate resources and preserve original files without rewriting them.
assets=[]
for d in records:
 if d.get('document'):assets.append(dict(record_id=d['id'],kind='main',**d['document']))
 for s in d.get('supplements',[]):
  if s.get('document'):assets.append(dict(record_id=d['id'],kind='supplement',**s['document']))
 for a in d['additional_versions']:assets.append(dict(record_id=d['id'],**a))
paths={a['pdf']:a for a in assets}
checks=[]
for rel,a in paths.items():
 p=R/rel;b=p.read_bytes()
 with pymupdf.open(p) as doc:
  text=(R/a['text']).read_text();first=doc[0].get_text(sort=True);repair=doc.is_repaired
  checks.append(dict(pdf=rel,sha256_matches=hashlib.sha256(b).hexdigest()==a['sha256'],page_count_matches=doc.page_count==a['pages'],text_exists=bool(text.strip()),preview_exists=(R/a['preview']).exists(),pages=doc.page_count,bytes=len(b),parser_repaired=repair))
# Title checks catch downloaded login pages or unrelated documents.
title_checks=[]
for d in records:
 if d['status']!='downloaded':continue
 with pymupdf.open(R/d['document']['pdf']) as doc:first=norm(' '.join(doc[i].get_text() for i in range(min(2,len(doc)))))
 tokens=[norm(w) for w in re.findall(r'[A-Za-z][A-Za-z0-9-]{3,}',d['title'])];tokens=[t for t in tokens if t]
 score=sum(t in first for t in tokens)/max(1,len(tokens));title_checks.append({'id':d['id'],'title_token_coverage_first_two_pages':round(score,3)})
 if score<.7:print('TITLE_REVIEW',d['title'],score,flush=True)
failed=[d for d in records if d['status']!='downloaded']
summary={'works_catalogued':len(records),'works_downloaded':len(records)-len(failed),'works_without_pdf':len(failed),'chat_references':len(coverage),'chat_downloaded':sum(d['status']=='downloaded' for d in coverage),'pdf_files':len(paths),'main_pdf_files':sum(a['kind']=='main' for a in paths.values()),'supplement_pdf_files':sum(a['kind']=='supplement' for a in paths.values()),'unique_pdf_hashes':len({a['sha256'] for a in paths.values()}),'bytes':sum(a['bytes'] for a in paths.values()),'validation_passed':all(all(d[k] for k in ['sha256_matches','page_count_matches','text_exists','preview_exists']) for d in checks)}
c.save_json(R/'library.json',dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),summary=summary,works=records,documents=list(paths.values()),chat_coverage=coverage))
c.save_json(R/'library_validation.json',dict(summary=summary,documents=checks,title_checks=title_checks,untracked_pdfs=sorted(str(p.relative_to(R)) for p in (R/'pdf').glob('*.pdf') if str(p.relative_to(R)) not in paths)))
c.save_json(R/'chat_coverage.json',coverage)
def label(d):return d['title'].replace('$\\text{S}^2$','S²').replace('S$^2$','S²').replace('Qua$^2$','Qua²').replace('D$^2$','D²').replace('|','\\|')
def links(d):
 a=d['document'];v=f"[PDF]({a['pdf']}) · [全文]({a['text']}) · [首页]({a['preview']})"
 for i,s in enumerate(d.get('supplements',[])):
  if s['status']=='downloaded':v+=f" · [补充{i+1}]({s['document']['pdf']})"
 seen={a['sha256']}|{s['document']['sha256'] for s in d.get('supplements',[]) if s.get('document')}
 for a in d['additional_versions']:
  if a['sha256'] not in seen:v+=f" · [原存版本]({a['pdf']})";seen.add(a['sha256'])
 return v

def venue(d):
 v=d['venue'];status=d.get('venue_status','')
 if v=='arXiv':return 'arXiv / 会议未核验'
 if status.startswith('verified_'):return v
 return v+'（归属未完全核验）'
lines=['# Diffusion / Flow 模型量化文献库','',f"归档日期：2026-12-06。**已下载 {summary['works_downloaded']} 篇不同论文，保存 {summary['pdf_files']} 份 PDF 文件**（{summary['main_pdf_files']} 份正文/不同版本，{summary['supplement_pdf_files']} 份独立补充材料；按 SHA256 去重为 {summary['unique_pdf_hashes']} 份）。另有 {len(failed)} 篇已定位、未取得公开 PDF。",'',f"chat.md 中识别的 {len(coverage)} 篇具体论文引用，已覆盖 {summary['chat_downloaded']} 篇；详见 [逐项覆盖表](CHAT_COVERAGE.md)。新增检索以 2024–2026 为范围；更早的论文仅保留聊天明确引用的基础方法。",'', '[检索范围与缺口](SEARCH_SCOPE.md) · [机器可读总目录](library.json) · [完整性检查](library_validation.json) · [素材说明](ASSETS.md)','', '会议归属标为已核验的条目，以官方论文集、会议日程或出版商 DOI 元数据为证。作者稿与正式版标题可能不同；保留原始文件、版本和来源，不将预印本默认视为顶会论文。','']
core=[];related=[];extra=[]
for d in records:
 if d['status']!='downloaded':continue
 if d.get('category')=='diffusion_quantization_2024plus':core.append(d)
 elif d['chat_aliases']:related.append(d)
 else:extra.append(d)
for heading,group in [('2024–2026 扩散模型量化及直接相关方法',core),('chat.md 的其他引用：FP4、VLA、RL、基础方法',related),('补充相关文献：期刊、其他会议与预印本',extra)]:
 lines+=['## '+heading,'',f'{len(group)} 篇。','', '| 论文 | 会议 / 状态 | 本地文件 | 来源 |','| --- | --- | --- | --- |']
 for d in sorted(group,key=lambda x:(x['venue'],x['title'])):lines.append(f"| {label(d)} | {venue(d)} | {links(d)} | [来源]({d.get('evidence_url',d.get('landing_url',d.get('pdf_url','')))}) |")
 lines+=['']
lines+=['## 未取得 PDF 的条目','','这些条目不计入已下载数量。已保留来源页面和失败原因；没有使用标题相似的其他论文代替。','', '| 论文 | 已定位来源 | 情况 |','| --- | --- | --- |']
for d in failed:
 note=d.get('availability_note',d.get('error',''))
 lines.append(f"| {label(d)} | [{d['venue']}]({d.get('evidence_url',d.get('landing_url',''))}) | {note} |")
(R/'INDEX.md').write_text('\n'.join(lines)+'\n')
lines=['# chat.md 论文覆盖表','',f"识别出 {len(coverage)} 篇具名论文引用，已下载 {summary['chat_downloaded']} 篇。以下按聊天名称映射到具体论文，避免简称和改名造成漏项。",'', '证据行号来自仓库现有的 `notes/chat_prose.md`；原始附件路径保存在检索说明中。','', '| 聊天名称 | 对应论文 | PDF / 状态 | 聊天证据行 |','| --- | --- | --- | --- |']
for m in coverage:
 d=byid.get(m['record_id']);target=f"[PDF]({m['pdf']})" if m['pdf'] else ('未取得 PDF：'+m['availability_note']);e=', '.join(str(x['line']) for x in m['evidence'][:3]);lines.append(f"| {m['name']} | {label(d) if d else '未匹配'} | {target} | {e} |")
(R/'CHAT_COVERAGE.md').write_text('\n'.join(lines)+'\n')
# Representative visual sheets: all main first pages are retained individually.
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
main=sorted([d for d in records if d['status']=='downloaded'],key=lambda d:d['title'])
for page in range(math.ceil(len(main)/20)):
 group=main[page*20:(page+1)*20];sheet=Image.new('RGB',(1120,320*math.ceil(len(group)/4)),'#eeeeee');draw=ImageDraw.Draw(sheet)
 for k,d in enumerate(group):
  x=(k%4)*280;y=(k//4)*320;im=Image.open(R/d['document']['preview']).convert('RGB');im=im.crop((0,0,im.width,int(im.height*.58)));im.thumbnail((270,275));sheet.paste(im,(x+5,y+5))
  title=re.sub(r'\s+',' ',label(d))
  for row in range(2):
   end=len(title)
   while end>0 and draw.textlength(title[:end],font=font)>265:end-=1
   draw.text((x+5,y+284+16*row),title[:end],fill='black',font=font);title=title[end:].lstrip()
 sheet.save(R/'previews'/f'library_contact_{page+1:02d}.jpg',quality=88)
print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
