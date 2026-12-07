"""CPU regression tests for promoting a measured FID140 coordinate to ordinary FID5000."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import pixart_pooled_coordinate_final5000 as final
import pixart_pooled_coordinate as fit
import pixart_pooled_coordinate_confirm as panel


CANDIDATE = panel.CANDIDATE
CONTROLS = (panel.ANCHOR, panel.CENTER, panel.BASE, panel.SECANT)
ARMS = (CANDIDATE, *CONTROLS)


class CoordinateGate(unittest.TestCase):
    def setUp(self):
        self.physical = {arm: 'packed-' + arm for arm in ARMS}
        self.fids = {arm: 60. for arm in CONTROLS}
        self.fids[CANDIDATE] = 59.5
        self.seconds = {arm: 1. for arm in ARMS}

    def test_strict_fid_advantage_against_each_control(self):
        self.assertTrue(final.gate(self.physical, self.fids, self.seconds))
        for arm in CONTROLS:
            for control_fid in (self.fids[CANDIDATE], self.fids[CANDIDATE] - .001):
                with self.subTest(control=arm, fid=control_fid):
                    self.assertFalse(final.gate(self.physical, dict(self.fids, **{arm: control_fid}), self.seconds))

    def test_latency_limit_is_inclusive_and_relative_to_svd32(self):
        self.seconds[panel.BASE] = 2.
        self.seconds[CANDIDATE] = 2.1
        self.assertTrue(final.gate(self.physical, self.fids, self.seconds))
        self.seconds[CANDIDATE] = np.nextafter(2.1, np.inf)
        self.assertFalse(final.gate(self.physical, self.fids, self.seconds))

    def test_duplicate_of_any_ordinary_control_is_ineligible(self):
        for arm in CONTROLS:
            with self.subTest(control=arm):
                physical = dict(self.physical, **{CANDIDATE: self.physical[arm]})
                self.assertFalse(final.gate(physical, self.fids, self.seconds))

    def test_nonfinite_fid_and_invalid_latency(self):
        for bad_fid in (np.nan, np.inf):
            with self.subTest(fid=bad_fid), self.assertRaises(ValueError):
                final.gate(self.physical, dict(self.fids, **{panel.SECANT: bad_fid}), self.seconds)
        with self.assertRaises(ValueError):
            final.gate(self.physical, self.fids, dict(self.seconds, **{panel.BASE: 0.}))


class CoordinateSelection(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        directory = self.stack.enter_context(TemporaryDirectory(dir=fit.parent.ROOT/'artifacts'))
        self.src = Path(directory)/'coordinate'
        self.out = self.src/'final5000'
        for module, path in ((fit,self.src),(panel,self.src),(final,self.out)):
            self.patch(module, 'OUT', new=path)
        for module, name in ((final.peer.previous,'grid-final'),(final.peer.full,'full-final'),(final.peer,'physical-final')):
            self.patch(module,'OUT',new=self.src.parent/name)
        self.gpu = self.patch(fit.parent, 'runtime', side_effect=AssertionError('selection used the GPU'))
        self.points = {
            panel.BASE: [0., 0.], panel.CENTER: [.5, .5], panel.ANCHOR: [.5, .375],
            panel.SECANT: [.29018935561180115, .25], CANDIDATE: [.375, .375],
        }
        self.physical = {a: 'packed-' + a for a in ARMS}
        self.seconds = {a: 1. for a in ARMS}

    def patch(self, module, name, **kwargs):
        return self.stack.enter_context(patch.object(module, name, **kwargs))

    def trained(self, promoted):
        winner = fit.LOW if promoted else fit.ANCHOR
        selected = self.physical[CANDIDATE if promoted else panel.ANCHOR]
        weights = self.src/'fit/winner_packed.pt'
        weights.parent.mkdir(parents=True, exist_ok=True)
        weights.write_bytes(b'fixture-weights')
        report = dict(
            advance=promoted, n=140, real_n=2500, winner=winner, gains=fit.POINTS[winner],
            fid=155. if promoted else 156., anchor_physical=self.physical[panel.ANCHOR],
            selected_physical=selected, physical={fit.ANCHOR:self.physical[panel.ANCHOR], winner:selected},
            packed_weights=str(weights.relative_to(fit.parent.ROOT)), packed_sha256=fit.digest(weights),
            base_fingerprint='fixture-base', design=fit.DESIGN, new_images=280,
        )
        fit.record(self.src/'fit.json', report)
        self.patch(fit,'verify_fit',return_value=report)
        return report

    def test_missing_fit_has_no_selection(self):
        with self.assertRaises(final.peer.Pending):
            final.select('implementation')
        self.assertFalse((self.out/'selection.json').exists())
        self.gpu.assert_not_called()

    def test_trained_anchor_closes_without_ordinary_or_final_banks(self):
        self.trained(promoted=False)
        with patch.object(panel, 'confirm', side_effect=AssertionError('rejected fit requested FID400')):
            decision = final.select('implementation')
        self.assertFalse(decision['advance'])
        completion = fit.read(self.out/'completion.json')
        self.assertEqual((completion['n'], completion['new_images']), (0,0))
        self.gpu.assert_not_called()

    def test_promoted_training_weight_needs_ordinary400_receipt(self):
        self.trained(promoted=True)
        with self.assertRaises(final.peer.Pending):
            final.select('implementation')
        self.assertFalse((self.out/'selection.json').exists())
        self.assertFalse((self.out/'completion.json').exists())
        self.gpu.assert_not_called()

    def measured400(self, trained, candidate_shift):
        """Run the ordinary-panel scorer on matched fixture banks and an existing timing session."""
        rows = [dict(id=str(i), category=str(i%10)) for i in range(400)]
        spec = dict(center=[.5,.5], scorer={'mode':'fixture'}, panels={'confirm':{'manifest':'ordinary-400'}})
        self.patch(panel.parent,'load',return_value=(spec,dict(confirm=rows)))
        self.patch(panel,'points_for_confirmation',return_value=self.points)
        self.patch(panel.line,'embedding_receipt',return_value='fixture-embeddings')
        ref = np.arange(400, dtype=np.float32)[:,None]/1000
        shifts = {a:2. for a in ARMS}
        shifts[panel.SECANT] = 1.
        shifts[CANDIDATE] = candidate_shift
        catalog = {self.physical[a]:(ref+shifts[a],self.src,a,'archive-'+a) for a in ARMS}
        prior = dict(physical={panel.poll.POLL:self.physical[panel.ANCHOR],
                               panel.poll.EXTRAPOLATED:self.physical[panel.SECANT]})
        self.patch(panel.line,'add_prior_banks',return_value=(catalog,ref,'real',{}, {},prior))
        self.patch(panel.parent,'packed_weights',return_value=({}, {a:a for a in ARMS}, self.physical))
        clock = self.src/'ordinary-clock.json'
        fit.record(clock,dict(median_seconds=self.seconds))
        timing = dict(session='ordinary-clock', path=str(clock.relative_to(fit.parent.ROOT)),
                      sha256=fit.digest(clock), arm={a:a for a in ARMS}, seconds=self.seconds)
        self.patch(panel.line,'timing_from_prior',return_value=timing)
        fit.record(self.src/'design.json',{'purpose':'fixture'})
        panel.confirm(spec,rows,trained)
        return fit.read(self.src/'confirm/completion.json')

    def test_ordinary_fd_control_alone_blocks_final_generation(self):
        trained = self.trained(promoted=True)
        report = self.measured400(trained,candidate_shift=1.25)
        candidate = report['scores'][CANDIDATE]['fid']
        self.assertGreater(candidate,report['scores'][panel.SECANT]['fid'])
        self.assertLess(candidate,min(report['scores'][a]['fid'] for a in (panel.BASE,panel.CENTER,panel.ANCHOR)))
        decision = final.select('implementation')
        self.assertFalse(decision['advance'])
        completion = fit.read(self.out/'completion.json')
        self.assertEqual((completion['n'],completion['new_images']), (0,0))
        self.gpu.assert_not_called()

    def test_ordinary_advantage_freezes_training_weight(self):
        trained = self.trained(promoted=True)
        self.measured400(trained,candidate_shift=.5)
        decision = final.select('implementation')
        self.assertTrue(decision['advance'])
        self.assertEqual((decision['chosen'],decision['gains']),(trained['selected_physical'],trained['gains']))
        self.assertFalse((self.out/'completion.json').exists())
        self.gpu.assert_not_called()

    def check_final_routing(self, stored_arms):
        rows = [dict(id=str(i), category=str(i%2)) for i in range(40)]
        real = np.arange(40,dtype=np.float32)[:,None]/40
        offsets = {CANDIDATE: 1., panel.ANCHOR: 2., panel.BASE: 3., panel.CENTER: 10.}
        plan = dict(final_manifest_sha256='final rows',labels_sha256='10 groups',references='jpeg archive',
                    scorer={'type':'fixture'},settings={'steps':20})
        decision = dict(advance=True, impl='registered', points=self.points, physical=self.physical,
                        anchor=self.physical[panel.ANCHOR], chosen=self.physical[CANDIDATE])
        fit.record(self.out/'selection.json',decision)

        def public_banks(*args):
            known = {self.physical[a]:(real+offsets[a], {'archive':'old-'+a}) for a in stored_arms}
            return known, real, {'archive':'matched JPEGs'}, {}, None

        self.patch(final,'prior',side_effect=public_banks)
        self.patch(final.peer,'register',return_value=(plan,{}, {},rows))
        self.patch(final.grid,'OUT',new=self.src.parent/'grid')
        self.patch(final.grid,'bind',return_value='grid implementation')
        self.patch(final.grid,'complete_references',return_value='jpeg archive')
        fit.record(final.grid.OUT/'protocol.json',{})
        fit.record(final.peer.full.OUT/'protocol.json',dict(spec={'grid_implementation':'grid implementation'}))
        self.patch(final.parent,'packed_weights',return_value=(self.points,{a:a for a in ARMS},self.physical))
        self.gpu.side_effect = None
        self.patch(final.grid,'Deployment')

        def measure(folder, panel_rows, arms, run, scorer, deploy):
            self.assertEqual(panel_rows,rows)
            banks = {a:real+offsets[a] for a in arms}
            return banks, dict(feature_sha256={a:'new-'+a for a in arms})

        new = self.patch(final.grid,'measure',side_effect=measure)
        def timing(folder, deploy, panel_rows, arms, run):
            fit.record(folder/'latency.json',dict(arms=arms,run=run),immutable=True)
            return {a:self.seconds[a] for a in arms}
        self.patch(final.grid,'benchmark',side_effect=timing)
        final.evaluate(decision)
        needed = [a for a in final.FINAL if a not in stored_arms]
        self.assertEqual(new.call_args.args[2],needed)
        report = fit.read(self.out/'confirmation.json')
        self.assertEqual(set(report['scores']),set(final.FINAL))
        self.assertEqual(set(report['timing']['seconds']),set(final.FINAL))
        self.assertEqual(report['new_images'],len(needed)*len(rows))
        self.assertEqual(report['sources'][panel.BASE]['archive'],'old-'+panel.BASE)
        self.assertEqual(report['points'][panel.ANCHOR],[.5,.375])
        self.assertEqual(len(report['deleted_scores']),10)
        self.assertTrue(report['contrasts'][panel.ANCHOR]['primary'])
        self.assertAlmostEqual(report['contrasts'][panel.ANCHOR]['delta'],-3.,places=5)
        final.evaluate(decision)
        self.assertIsNone(new.call_args.args[-1])
        self.gpu.assert_called_once()

    def test_final_renders_actual_anchor_if_only_center_is_available(self):
        self.check_final_routing([panel.BASE,panel.CENTER])

    def test_final_reuses_matching_ordinary_anchor(self):
        self.check_final_routing([panel.BASE,panel.ANCHOR])


if __name__ == '__main__':
    unittest.main()
