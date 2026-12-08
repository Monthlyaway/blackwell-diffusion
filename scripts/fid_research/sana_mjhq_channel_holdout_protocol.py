"""Register the ordinary MJHQ confirmation before fitting the 32-channel SANA terminal update."""
from pathlib import Path

import sana_cfg_image_fid as cfg
import sana_mjhq_channel_capture as cap

ROOT, OUT, head, study = cap.ROOT, cap.OUT, cap.head, cfg.study
read, digest, objhash, freeze, require = cfg.read, cfg.digest, cfg.objhash, cfg.freeze, cfg.require
ARMS = cfg.CONFIRM
LATENCY_BOUND = 1.05


def register():
    before = OUT/'holdout_protocol.json'
    if not before.exists():
        require(not any((OUT/name).exists() for name in ('capture','smoke.json','stock_fid.json','gradients',
                                                         'proposals.json','search','selection.json','confirm')),
                'Register before generating images for this experiment')
    training, capture = cap.register()
    parent = read(cap.PARENT)
    fit = read(OUT/'optimizer_protocol.json')
    rows = read(cap.midpoint.CONFIRM)
    panel = parent['confirm']
    hashes = [digest(Path(r['reference_image'])) for r in rows]
    groups = head.panels.group_receipt(rows)
    require(len(training)==120 and len(rows)==400 and
            digest(cap.midpoint.CONFIRM)==panel['manifest_sha256'] and objhash(rows)==panel['ordered_rows_sha256']
            and groups['groups_sha256']==panel['groups_sha256'] and objhash(hashes)==panel['references_sha256']
            and fit['n']==120 and fit['capture_protocol_sha256']==digest(OUT/'capture_protocol.json')
            and all(digest(ROOT/p)==sha for p,sha in fit['source_sha256'].items())
            and all(d==0 for ex in capture['exclusions'].values() for d in ex.values()),
            'Changed training inputs, disjointness, four-arm confirmation rows or real reference images')
    keys = ('settings','tf32','stock_transformer','stock_head_words','native_projections','total_projections',
            'pipeline_sha256','encoder','bf16_transformer','bf16_and_shared_assets','wheel','scorer','timesteps','sigmas')
    spec = {k:parent[k] for k in keys}
    spec.update(arms=list(ARMS), n=400, train_n=120, confirm=panel, manifest=str(cap.midpoint.CONFIRM.relative_to(ROOT)),
                train120_sha256=capture['panel_sha256'], capture_sha256=digest(OUT/'capture_protocol.json'),
                optimizer_sha256=digest(OUT/'optimizer_protocol.json'), parent_sha256=cap.PARENT_SHA,
                source_sha256=digest(Path(__file__)), order_sha256=objhash(head.orders(rows,ARMS,'masked-kv/confirm')),
                disjoint=capture['exclusions'], latency_bound=LATENCY_BOUND,
                trigger='Use the global minimum actual native FID120 from the verified optimizer selection, with its registered tie order. If stock wins, terminate with zero new confirmation images, warmups or timed calls.',
                quality='A nonzero winner receives the full ordinary 20-step generation on all 400 matched prompts, seeds and real images on each of four arms. Inject only the chosen 32 fixed channel gains on the final update. Render four fresh PNGs per prompt in the registered balanced order. Measure full 2048-feature clean Inception FID per arm.',
                statistics='Report all four FIDs, native and BF16 selected minus stock, and native minus BF16 difference of these effects. Report paired, category-balanced ten-group delete estimates and t(9) intervals for these contrasts. The same 400 rows were used in earlier SANA research.',
                clock='For each arm use three warmups and ten synchronized, interleaved batch-one calls timed from cached text embedding through decoded PIL. Remove quality observers during timing. Report selected/stock latency separately on native and BF16 and native speedup versus BF16 for both solvers.',
                promote='A nonzero winner advances only if native selected FID400 is strictly lower than native stock and their selected/stock ratio of median seconds is at most 1.05. The BF16 contrast and deletion interval are descriptive.')
    freeze(before,spec)
    return rows, spec


if __name__=='__main__':
    register()
