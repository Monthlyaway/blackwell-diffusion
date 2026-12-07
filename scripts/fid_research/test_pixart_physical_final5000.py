"""CPU tests of prospective FID400 promotion, reuse, paired scoring and pending states."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

import pixart_physical_final5000 as final


class PhysicalFinalTest(TestCase):
    def entries(self):
        return {m:dict(status='measured',physical=m,fid=2.,center_fid=3.,svd_fid=4.,
                       seconds=1.05,center_seconds=1.,sources={}) for m in final.METHODS}

    def test_strict_gates_ties_and_aliases(self):
        entries=self.entries()
        rows,win=final.pick(entries,'svd','grid')
        self.assertEqual(win,final.METHODS[0])
        self.assertTrue(all(x['passes'] for x in rows.values()))
        entries['physical_fd']['fid']=3.
        entries['observed_poll']['physical']='grid'
        entries['local_secant']['seconds']=np.nextafter(1.05,2.)
        self.assertIsNone(final.pick(entries,'svd','grid')[1])
        entries['observed_poll'].update(physical='physical_fd',fid=1.)
        candidates,selected=final.pick(entries,'svd','grid')
        self.assertIsNone(selected)
        self.assertTrue(candidates['observed_poll']['individual_gate'])
        self.assertEqual(candidates['observed_poll']['representative'],'physical_fd')
        entries['local_secant']=dict(status='fit_gate_closed',n=0)
        entries['physical_fd']['fid']=1.9
        entries['observed_poll'].update(physical='distinct',fid=1.8)
        self.assertEqual(final.pick(entries,'svd','grid')[1],'observed_poll')
        entries['physical_fd']['svd_fid']=1.9
        self.assertFalse(final.pick(entries,'svd','grid')[0]['physical_fd']['passes'])
        entries['observed_poll']['seconds']=float('nan')
        with self.assertRaises(ValueError):
            final.pick(entries,'svd','grid')

    def test_candidate_identity_and_unchanged_reference_scores(self):
        d=dict(advance=True,roles={'full':'candidate'},weights_sha256={'candidate':'fp'})
        self.assertTrue(final.reuse_candidate('fp',d))
        self.assertFalse(final.reuse_candidate('different',d))
        self.assertFalse(final.reuse_candidate('fp',dict(d,advance=False)))
        labels=np.repeat(np.arange(10),2)
        ref=np.random.default_rng(12).normal(size=(20,4)).astype('float32')
        banks={'reference':ref,**{a:ref+(1+i)*.3 for i,a in enumerate(final.ROLES)}}
        indexes=[slice(None),*(labels!=i for i in range(10))]
        every=[final.previous.gaussian_scores({a:banks[a] for a in final.ROLES},ref,idx) for idx in indexes]
        cached={a:[m[a] for m in every] for a in final.ROLES}
        with patch.object(final.previous,'gaussian_scores',side_effect=AssertionError('Recomputed existing FID')):
            received=final.summary(banks,cached,labels)
        self.assertEqual(received['scores'],every[0])
        self.assertEqual(received['newly_scored_roles'],[])
        controls={k:v for k,v in cached.items() if k!='physical'}
        with patch.object(final.previous,'gaussian_scores',wraps=final.previous.gaussian_scores) as score:
            own=final.summary(banks,controls,labels)
        self.assertEqual(own['scores'],every[0])
        self.assertEqual(own['deleted_scores'],every[1:])
        self.assertEqual(own['newly_scored_roles'],['physical'])
        self.assertEqual(score.call_count,11)
        for args, _ in score.call_args_list:
            self.assertEqual(set(args[0]),{'physical'})
            self.assertIs(args[1],ref)
        self.assertEqual(own['contrasts'], received['contrasts'])
        for role in (final.CENTER,final.BASE,final.MIXED):
            d=own['contrasts']['physical_minus_'+role]
            self.assertAlmostEqual(d['delta'],every[0]['physical']['fid']-every[0][role]['fid'])
            self.assertEqual(d['primary'],role!=final.MIXED)

    def test_pending_closed_selection_and_no_generation(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            helpers=[patch.object(final,'OUT',root),patch.object(final,'final_started',return_value=False)]
            for ctx in helpers:
                self.enterContext(ctx)
            for x in ('protocol','alias_protocol'):
                (root/(x+'.json')).write_text('{}')
            with self.assertRaises(final.Pending):
                final.require_files([root/'missing'])
            with self.assertRaises(final.Pending):
                final.selection({},None,None,'impl',create=False)
            self.assertFalse((root/'selection.json').exists())
            entries=self.entries()
            for e in entries.values():
                e['fid']=4.
            items,winner=final.pick(entries,'svd','grid')
            record=dict(advance=False,winner=winner,candidates=items,weights_sha256={final.BASE:'svd',final.CENTER:'grid'},
                        sources={},protocol=final.digest(root/'protocol.json'),alias_rule=final.digest(root/'alias_protocol.json'),
                        implementation='impl')
            with patch.object(final,'freeze',return_value=record) as freeze:
                decision=final.selection({},None,None,'impl',create=True)
                decision=final.selection({},None,None,'impl',create=True)
                self.assertEqual(freeze.call_count,1)
            with patch.object(final,'final_public',side_effect=AssertionError('Opened final or GPU')):
                final.evaluate({},[],decision)
            self.assertEqual(final.read(root/'completion.json')['n'],0)
            self.assertFalse((root/'execution.json').exists())
            saved=final.read(root/'selection.json')
            saved['advance']=True
            (root/'selection.json').write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError,'differs from validated'):
                final.selection({},None,None,'impl')

    def test_late_new_selection_and_orphan_image_are_rejected(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            with patch.object(final,'OUT',root),patch.object(final,'final_started',return_value=True):
                with self.assertRaisesRegex(ValueError,'after final generation'):
                    final.selection({},None,None,'impl',create=True)
                p=root/'ordinary/images/physical/a.png'
                p.parent.mkdir(parents=True)
                p.write_bytes(b'original')
                with patch.object(final.grid,'orders',return_value={'id':['physical']}):
                    with self.assertRaisesRegex(ValueError,'Unreceipted'):
                        final.fresh_candidate([dict(id='id',filename='a')],'run',{},object())
                self.assertEqual(p.read_bytes(),b'original')

    def test_publish_feature_receipt_from_completed_native_rows(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            self.enterContext(patch.object(final,'OUT',root/'study'))
            self.enterContext(patch.object(final.parent,'ROOT',root))
            row=dict(filename='a',id='id',seed=7,category='example')
            arm='physical'
            folder=final.OUT/'ordinary'
            image=folder/'images'/arm/'a.png'
            image.parent.mkdir(parents=True)
            image.write_bytes(b'fixture')
            receipt=folder/'rows/a.json'
            final.record(receipt,dict(run='run',id='id',seed=7,order=[arm],images={arm:final.digest(image)}))
            prov=dict(run='run',source=arm,ordered_receipts_sha256=final.parent.objhash([final.digest(receipt)]),
                      image_hashes=[final.digest(image)])
            path=folder/'features/physical.npz'
            path.parent.mkdir()
            matrix=np.ones((1,2048),dtype=np.float32)
            np.savez(path,ids=['id'],features=matrix,provenance=json.dumps(prov))
            for attempt in range(2):
                bank,source=final.fresh_candidate([row],'run',{},None)
                np.testing.assert_array_equal(bank,matrix)
                self.assertEqual(source['archive'],final.digest(path))
                self.assertEqual(final.read(folder/'feature_receipt.json')['source'],source)


if __name__=='__main__':
    main()
