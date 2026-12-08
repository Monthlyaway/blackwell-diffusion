from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_sana_ff_up as reader
import sana_ff_up_fid as study
import sana_ff_up_confirm as confirm
import sana_ff_up_isolated as isolated


class OrdinaryFFUP(unittest.TestCase):
    def setUp(self):
        s=ExitStack()
        self.addCleanup(s.close)
        self.stack=s
        tmp=Path(s.enter_context(TemporaryDirectory()))
        self.results=tmp/'results'
        self.root=self.results/'sana/ff_up_fid_v1'
        self.local=tmp/'images'
        self.manifest=tmp/'holdout.json'
        for obj,key,v in ((plot,'ROOT',tmp),(plot,'RESULTS',self.results),(study,'OUT',self.root),(study,'LOCAL',self.local),
                          (study.cap.midpoint,'CONFIRM',self.manifest)):
            s.enter_context(patch.object(obj,key,v))
        protocol=self.put(self.root/'protocol.json',dict(model='SANA'))
        s.enter_context(patch.object(isolated,'PROTOCOL',protocol))
        selection=self.put(self.root/'selection.json',dict(winner='fixture'))
        self.fit=s.enter_context(patch.object(reader,'fit',return_value=dict(winner='negative',gain=-1.,selected_sha256='physical',
            train_prompt_ids=[f't{i}' for i in range(120)],selection_sha256=selection,selection=plot.rel(self.root/'selection.json'))))
        s.enter_context(patch.object(study.cap.head.panels,'embeddings',return_value='embeddings'))
        self.identity=dict(protocol=protocol,selection=selection,winner='negative')
        self.points,self.terms=[],[]

    def put(self,path,data):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data))
        return plot.digest(path)

    def collect(self):
        return reader.collect(plot,self.points,self.terms)

    def test_partial_then_closed_never_publish_fit_as_ordinary(self):
        self.put(self.root/'stencil.json',{'scores':{'stock':10}})
        self.assertIsNone(self.collect())
        self.fit.assert_not_called()
        self.fit.return_value['winner']='stock'
        self.put(self.root/'confirmation.json',{**self.identity,'winner':'stock','new_ordinary_pngs':0})
        report=self.collect()
        self.assertIn('zero ordinary',reader.markdown(report)[0])
        (self.root/'confirm400').mkdir()
        with self.assertRaisesRegex(ValueError,'after FF-UP stock'):
            self.collect()
        self.assertEqual((self.points,self.terms),([],[]))

    def data(self,selected_scale):
        rows=[dict(id=f'h{i}',filename=f'row{i}',seed=i,category=f'cat{i%10}') for i in range(400)]
        panel=self.put(self.manifest,rows)
        labels=confirm.groups(rows)
        folder=self.root/'confirm400'
        run=self.put(folder/'run.json',dict(protocol=self.identity['protocol'],selection=self.identity['selection'],
                        manifest=panel,groups=study.cap.head.panels.group_receipt(rows),physical='physical',embeddings='embeddings'))
        hashes={a:[] for a in reader.ARMS}
        x=np.zeros((400,2048),dtype=np.float32)
        x[:,0]=np.arange(400)%5
        arrays={'reference':x}
        for a,val in [('stock',1.),('selected',selected_scale)]:
            arrays[a]=x.copy()
            arrays[a][:,0]+=val
            for i,r in enumerate(rows):
                path=self.local/'confirm400'/a/(r['filename']+'.png')
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(f'fixture physical image {a} {i}'.encode())
                signature=plot.digest(path)
                hashes[a].append(signature)
                self.put(folder/a/(r['filename']+'.json'),dict(run=run,id=r['id'],seed=i,arm=a,png=signature,
                         order=list(reader.ARMS if i%2==0 else reader.ARMS[::-1])))
        archive=folder/'features.npz'
        np.savez_compressed(archive,ids=[r['id'] for r in rows],groups=labels,**arrays)
        clock=dict(run=run,ids=[r['id'] for r in rows[:13]],measured_seconds={'stock':[1.]*10,'selected':[1.01]*10},
                   warmup_seconds={a:[2.]*3 for a in hashes},pngs={a:h[:13] for a,h in hashes.items()})
        clock_hash=self.put(folder/'latency.json',clock)
        original=confirm.paired
        def fast(arrays,real,labels):
            return original({a:x[:,:1] for a,x in arrays.items()},real[:,:1],labels)
        stats=fast({'offset':arrays['selected'],'stock':arrays['stock']},x,labels)
        self.stack.enter_context(patch.object(confirm,'paired',side_effect=fast))
        end=dict(**self.identity,run=run,scores=dict(stock=stats['scores']['stock'],selected=stats['scores']['offset']),
                 delta=stats['delta'],deleted=stats['deleted'],t95=stats['t95'],new_ordinary_pngs=800,clock=clock_hash,
                 pngs=hashes,features=plot.digest(archive),promoted=stats['delta']<0,median_seconds=dict(stock=1.,selected=1.01),latency_ratio=1.01)
        self.put(self.root/'confirmation.json',end)
        return end

    def test_genuine_ordinary_bank_and_two_resident_clock_publish_on_loss(self):
        self.data(1.5)
        report=self.collect()
        self.assertFalse(report['promoted'])
        self.assertEqual(report['status'],'measured')
        self.assertEqual({p['method']:p['seconds'] for p in self.points},dict(stock=1.,selected=1.01))
        self.assertTrue(all(p['count']==400 and p['calls']==10 for p in self.points))
        self.assertEqual(len({p['feature_sha256'] for p in self.points}),1)
        self.assertEqual(len({json.loads(p['parameters_json'])['feature_array_sha256'] for p in self.points}),2)
        self.assertTrue(all(json.loads(p['parameters_json'])['timed_resident_native_modules']==2 for p in self.points))
        self.assertEqual(self.terms[0]['difference'],report['paired']['difference'])
        self.assertTrue(self.terms[0]['primary'])

    def test_promotion_and_rejection_of_reassigned_clock_or_ordinary_png(self):
        self.data(.5)
        self.assertTrue(self.collect()['promoted'])
        self.points.clear()
        self.terms.clear()
        clock=self.root/'confirm400/latency.json'
        record=plot.read(clock)
        damaged={**record,'pngs':{**record['pngs'],'stock':record['pngs']['selected']}}
        end=plot.read(self.root/'confirmation.json')
        self.put(self.root/'confirmation.json',{**end,'clock':self.put(clock,damaged)})
        with self.assertRaisesRegex(ValueError,'timed-image'):
            self.collect()
        self.put(clock,record)
        self.put(self.root/'confirmation.json',end)
        (self.local/'confirm400/selected/row399.png').write_bytes(b'foreign')
        with self.assertRaisesRegex(ValueError,'ordinary source pixels'):
            self.collect()
        self.assertEqual((self.points,self.terms),([],[]))


if __name__=='__main__':
    unittest.main()
