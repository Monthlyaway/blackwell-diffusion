"""Exercise plotting gates, aliases and timing provenance for reference-choice FID400."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import plot_fid_latency as plot
import plot_pixart_reference_choice as chart
from plot_deployment_summary import panel_rows
from test_plot_pixart_masked_kv import save

study = chart.study


class ReferenceChoicePlotTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        root = Path(self.stack.enter_context(TemporaryDirectory(dir=plot.ROOT)))
        self.stack.enter_context(patch.object(study, "OUT", root))
        self.done = root/"confirm/completion.json"
        self.selection = root/"selection.json"
        self.clock = root/"confirm/latency.json"
        self.points, self.intervals, self.pending = [], [], []

    def collect(self):
        return chart.collect(plot, self.points, self.intervals, self.pending)

    def test_pending_or_closed_never_draws_an_ordinary_point(self):
        self.assertIsNone(self.collect())
        self.assertEqual(self.pending[-1]["missing"], [plot.rel(self.selection)])
        save(self.selection, {})
        self.assertIsNone(self.collect())
        self.assertEqual(self.pending[-1]["missing"], [plot.rel(self.done)])
        save(self.done, dict(status="not_advanced", n=0, new_images=0))
        self.assertEqual(self.collect()["status"], "not_advanced")
        self.assertEqual((self.points,self.intervals), ([],[]))
        save(self.done, dict(status="not_advanced", n=0, new_images=0, scores={"a":1.}))
        with self.assertRaisesRegex(ValueError, "cannot have measured"):
            self.collect()

    def wire_measured(self, *, alias):
        large, matched = study.LARGE, study.MATCHED
        roles = {large:"terminal_1", matched:"terminal_1" if alias else "full_0",
                 study.BASE:study.BASE, study.CENTER:study.CENTER}
        representatives = {}
        timed = {r:representatives.setdefault(a,r) for r,a in roles.items()}
        seconds = {r:1.+.01*i for i,r in enumerate(representatives.values())}
        clk = dict(samples={r:[dict(seconds=v)]*10 for r,v in seconds.items()}, median_seconds=seconds)
        clock_sha = save(self.clock, clk)
        timing = dict(path=plot.rel(self.clock), sha256=clock_sha, scope="ordinary", session="session",
                      arm=timed, seconds={r:seconds[t] for r,t in timed.items()})
        vals = {"terminal_1":89., "full_0":90., study.BASE:93., study.CENTER:92.}
        choices = {large:roles[large], matched:roles[matched]}
        selected = dict(winners=choices, scores={}, real_n={large:2500,matched:100},
                        reference_features_sha256={large:"real2500",matched:"real100"})
        save(self.selection, selected)
        def result_for(role):
            delta = vals[roles[large]]-vals[roles[role]]
            return dict(full=dict(delta=dict(fid=delta)), intervals=dict(fid=dict(approximate_t95=[delta,delta])))
        end = dict(n=400, real_n=400, status="measured", stage="confirm", manifest="panel", roles=roles,
                   primary=large+"_minus_"+matched, timing=timing, new_images=0 if alias else 400,
                   reference_sha256="ref", physical={r:"weights_"+a for r,a in roles.items()},
                   scores={r:dict(fid=vals[a]) for r,a in roles.items()},
                   sources={r:dict(path=a+".npz",sha256="archive_"+a) for r,a in roles.items()},
                   contrasts={k:result_for(k) for k in (matched,study.BASE,study.CENTER)})
        rows = [dict(id=str(i),category=str(i%10)) for i in range(400)]
        save(self.done, end)
        stack = self.stack
        panels = dict(fit=[],confirm=rows)
        stack.enter_context(patch.object(study.parent, "load", return_value=({"panels":{"confirm":{"manifest":"panel"}}},panels)))
        stack.enter_context(patch.object(study, "register", return_value="impl"))
        stack.enter_context(patch.object(study, "select", return_value=selected))
        return stack.enter_context(patch.object(study, "confirm", return_value=end))

    def test_measured_rows_include_sources_and_ordinary_paired_contrasts(self):
        replay = self.wire_measured(alias=False)
        audit = self.collect()
        replay.assert_called_once()
        self.assertEqual(len(self.points), 4)
        self.assertTrue(all((r["calls"],r["count"],r["native_projection_count"])==(10,400,280) for r in self.points))
        self.assertTrue(all(r["score_sha256"]==plot.digest(self.done) and r["timing_sha256"]==plot.digest(self.clock)
                            and r["selection_sha256"]==plot.digest(self.selection) for r in self.points))
        self.assertEqual(len(self.intervals), 3)
        primary, = [r for r in self.intervals if r["primary"]]
        self.assertEqual((primary["candidate"],primary["baseline"],primary["difference"]), ("terminal_1","full_0",-1.))
        self.assertEqual(audit["reference_sha256"], "ref")
        self.assertEqual(panel_rows(self.points, "pixart"), self.points)
        larger = dict(self.points[0], protocol="pixart_trajectory5000",count=5000)
        self.assertEqual(panel_rows(self.points+[larger], "pixart"), [larger])

    def test_selection_alias_collapses_and_timing_archive_tampering_fails(self):
        self.wire_measured(alias=True)
        audit = self.collect()
        self.assertEqual(len(self.points), 3)
        self.assertEqual(audit["contrasts"][study.MATCHED]["delta"],0.)
        self.assertIn(chart.NAMES[study.MATCHED], self.points[0]["label"])
        save(self.clock, {})
        with self.assertRaisesRegex(ValueError, "latency archive changed"):
            self.collect()


if __name__ == "__main__":
    unittest.main()
