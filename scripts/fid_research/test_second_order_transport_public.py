"""Prospective selector regressions on mocked ordinary image receipts, independent of research outcomes."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import second_order_transport_public as study
from search_fid_features import cache_features


class Extractor:
    def fid_features(self,files):
        arr=np.zeros((len(files),2048),np.float32)
        for i,p in enumerate(files):
            with Image.open(p) as im:
                arr[i,0]=im.getpixel((0,0))[0]
        return arr


class Prospective(unittest.TestCase):
    def test_budget_and_same_rows_in_both_sessions(self):
        rows=[dict(id=str(i),category=str(i%10)) for i in range(400)]
        ix=study.study.strata(rows)
        self.assertEqual(len(ix),128)
        self.assertEqual({rows[i]['id'] for i in ix},{rows[399-i]['id'] for i in study.study.strata(rows[::-1])})
        sample=dict(stock=dict(first=0.,second=0.,raw=0.),static=dict(first=-2.,second=4.,raw=0.),
                    moment=dict(first=2.,second=-2.,raw=0.))
        means,picks=study.choices({p:sample for p in study.PASSES})
        self.assertEqual(picks,dict(raw='stock',first='static',second='moment'))
        self.assertEqual(means['first']['static'],-2.)

    def test_future_sources_and_subset_order(self):
        with TemporaryDirectory() as t,ExitStack() as st:
            root=Path(t)
            owner,donor=root/'fd',root/'ls'
            st.enter_context(patch.multiple(study,ROOT=root,HEAD=owner,DONOR=donor))
            stage='search-a'
            attempt='1'*32
            x=owner/stage/'attempts'/attempt/stage
            y=donor/stage
            physical=dict(stock='original',static='LS',moment='FD')
            donor_p=dict(stock='original',static='LS',late='late')
            scorer=dict(mode='clean',device='cuda',batch_size=8)
            study.record(owner/'protocol.json',dict(scorer=scorer,physical=physical))
            study.record(donor/'protocol.json',dict(physical=donor_p))
            study.record(donor/'selection.json',{})
            rows=[]
            for i in range(4):
                p=root/(str(i)+'.jpg')
                Image.new('RGB',(8,8),(i*40,0,0)).save(p)
                rows.append(dict(id='row'+str(i),filename=str(i),seed=i,reference_image=str(p)))
            cohort=dict(ordered_rows_sha256=study.objhash(rows))
            study.record(y/'execution.json',dict(protocol_sha256=study.digest(donor/'protocol.json'),cohort=cohort,
                         stage=stage,physical=donor_p,embeddings_sha256='same',scorer=scorer))
            study.record(x/'execution.json',dict(protocol=study.digest(owner/'protocol.json'),cohort=cohort,
                         stage=stage,physical={'moment':'FD'},embeddings='same',scorer=scorer))
            def session(folder,arms):
                run=study.digest(folder/'execution.json')
                sig={}
                for a in arms:
                    paths=[]
                    for i,r in enumerate(rows):
                        f=folder/'images'/a/(r['filename']+'.png')
                        f.parent.mkdir(parents=True,exist_ok=True)
                        Image.new('RGB',(8,8),(int(i*50),0,0)).save(f)
                        paths.append(f)
                        p=folder/'rows'/(r['filename']+'.json')
                        row=study.read(p) if p.exists() else dict(run=run,id=r['id'],seed=r['seed'],images={})
                        row['images'][a]=study.digest(f)
                        study.record(p,row)
                    out=folder/'features'/(a+'.npz')
                    meta=dict(run=run,source=a,ordered_receipts_sha256='observed')
                    cache_features(out,Extractor(),rows,paths,scorer,meta)
                    sig[a]=study.digest(out)
                out=folder/'features/reference.npz'
                meta=dict(run=run,source='reference',ordered_receipts_sha256='observed')
                cache_features(out,Extractor(),rows,[Path(r['reference_image']) for r in rows],scorer,meta)
                sig['reference']=study.digest(out)
                return dict(run=run,ordinary=dict(run=run,n=len(rows),ordered_receipts_sha256='observed',feature_sha256=sig))
            a=session(y,['stock','static'])
            b=session(x,['moment'])|dict(attempt=attempt,folder=str(x.relative_to(root)))
            study.record(y/'completion.json',a)
            study.record(owner/stage/'completion.json',b)
            entry=dict(donor_completion=study.digest(y/'completion.json'),moment_completion=study.digest(owner/stage/'completion.json'),
                       embeddings='same',donor_run=a['run'],moment_run=b['run'],feature_sha256=dict(
                       stock=a['ordinary']['feature_sha256']['stock'],static=a['ordinary']['feature_sha256']['static'],
                       moment=b['ordinary']['feature_sha256']['moment']))
            choice=dict(protocol=study.digest(owner/'protocol.json'),sessions={stage:entry})
            study.record(owner/'selection.json',choice)
            gate=dict(sibling=study.digest(donor/'selection.json'),static_study=study.digest(owner/'selection.json'))
            samples,ref=study.search_data(stage,rows,[2,0],gate,choice)
            self.assertEqual(ref.shape,(2,2048))
            self.assertEqual(list(samples['moment'][:,0]),[100.,0.])
            (x/'images/moment/2.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'PNG'):
                study.search_data(stage,rows,[2,0],gate,choice)

    def test_independent_holdout_preserves_pair_direction_and_same_arm(self):
        with TemporaryDirectory() as t,ExitStack() as st:
            root=Path(t)
            head,out=root/'head',root/'result'
            st.enter_context(patch.multiple(study,ROOT=root,HEAD=head,OUT=out))
            rows=[dict(id=str(i)) for i in range(400)]
            study.record(root/'manifest.json',rows)
            phys=dict(stock='original',static='LS',moment='FD')
            spec=dict(panels=dict(confirm=dict(manifest='manifest.json')),physical=phys,scorer={})
            study.record(head/'protocol.json',spec)
            attempt='2'*32
            folder=head/'confirm/attempts'/attempt/'confirm'
            gate='original-choices'
            proc=dict(protocol=study.digest(head/'protocol.json'),stage='confirm',arms=study.ARMS,physical=phys,
                      cohort=dict(ordered_rows_sha256=study.objhash(rows)),gate=gate)
            study.record(folder/'execution.json',proc)
            run=study.digest(folder/'execution.json')
            hashes={k:k+'-archive' for k in ['reference',*study.ARMS]}
            native=dict(run=run,attempt=attempt,folder=str(folder.relative_to(root)),ordinary=dict(run=run,feature_sha256=hashes))
            study.record(head/'confirm/completion.json',native)
            fids=dict(stock=1.,static=4.,moment=0.)
            contrasts={'moment_minus_static':dict(value=-4.,t95=[-6.,-2.]),
                       'moment_minus_stock':dict(value=-1.,t95=[-2.,0.]),
                       'static_minus_stock':dict(value=3.,t95=[2.,4.])}
            result=dict(holdout_completion_sha256=study.digest(head/'confirm/completion.json'),protocol=proc['protocol'],
                        both_selections_sha256=gate,features=hashes,physical=phys,fids=fids,contrasts=contrasts,
                        seconds=dict(stock=.5,static=.51,moment=.52))
            study.record(head/'confirmation.json',result)
            study.record(head/'completion.json',dict(status='measured',n=len(rows),both_selections=gate,
                         confirmation_sha256=study.digest(head/'confirmation.json')))
            (head/'verified.sha256').write_text(study.digest(head/'completion.json')+'  head/completion.json'+chr(10))
            pick=dict(parent=gate,choices=dict(raw='moment',first='moment',second='stock'))
            study.record(out/'prospective_choices.json',pick)
            st.enter_context(patch.object(study,'select',return_value=pick))
            def synthetic(folder,rows,arm,receipt,scorer,ix):
                val={'stock':1.,'static':2.,'moment':0.,'reference':0.}[arm]
                return np.full((len(ix),1),val)
            st.enter_context(patch.object(study,'checked_bank',side_effect=synthetic))
            got=study.heldout({})
            self.assertEqual(got['best'],'moment')
            self.assertEqual(got['regret'],dict(raw=0.,first=0.,second=1.))
            self.assertEqual(got['second_minus_first'],dict(delta=1.,t95=[0.,2.]))
            self.assertEqual(got['selected_minus_stock']['second'],dict(delta=0.,t95=[0.,0.]))
            (head/'verified.sha256').write_text('wrong')
            with self.assertRaisesRegex(ValueError,'CPU verification'):
                study.heldout({})

    def test_confirmation_cannot_precede_new_selection(self):
        with TemporaryDirectory() as t:
            root=Path(t)
            (root/'head/confirm').mkdir(parents=True)
            with patch.multiple(study,OUT=root,HEAD=root/'head',DONOR=root/'donor'):
                with self.assertRaisesRegex(ValueError,'Freeze subset'):
                    study.select({})


if __name__=='__main__':
    unittest.main()
