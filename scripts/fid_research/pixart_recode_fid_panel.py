"""Allocate the next unused, independently reserved MJHQ400 for the stored-scale study."""
from collections import Counter
import fcntl
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pixart_lattice_fid_panels as panels

ROOT=panels.ROOT
OUT=ROOT/'results/pixart/activation_recode_fid_v1'
LATTICE=panels.OUT/'confirm400.json'


def prepare():
    out=OUT
    out.mkdir(exist_ok=True,parents=True)
    with (out/'.panel.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        audit_path=out/'panel_audit.json'
        saved=panels.read(audit_path) if audit_path.is_file() else None
        pending=out/'.panel-pending.json'
        if saved is None:
            panels.ensure_prospective(out)
        old=saved or (panels.read(pending) if pending.exists() else None)
        bank=ROOT/'results/fid_protocol/real_fit2500'
        spec=panels.read(bank/'protocol.json')
        data=panels.DATA
        archive,metadata=data/'mjhq30k_imgs.zip',data/'meta_data.json'
        panels.check(panels.digest(archive)==spec['archive_sha256'] and panels.digest(metadata)==spec['metadata_sha256'],
                     'Different source archive or metadata')
        meta=panels.read(metadata)
        pinned={ROOT/'artifacts/data'/(k+'.json'):spec['excluded'][k]['manifest_sha256'] for k in panels.HISTORICAL}
        pinned.update({bank.parent/(k+'.json'):spec['excluded'][k]['manifest_sha256'] for k in panels.REGISTERED})
        pinned[bank/'manifest.json']=spec['manifest_sha256']
        pinned[LATTICE]=panels.read(panels.OUT/'panel_audit.json')['manifest_sha256']
        required=panels.REQUIRED | {str(LATTICE.relative_to(ROOT))} | {str(p.relative_to(ROOT)) for p in pinned}
        excluded,materialized,inventory=panels.inventory(ROOT,out,meta,pinned,old['inventory'] if old else None)
        panels.check(required<=set(inventory['input_manifests']), 'Missing prior evaluation inputs')
        if saved is None:
            panels.install(pending,panels.json_bytes(dict(inventory=inventory)))
        with ZipFile(archive) as z:
            # Inherit the same fixed priority ordering and exclude all previously reserved rows.
            rows,proof=panels.reserve(meta,z,excluded,materialized,40,out)
            hashes=[]
            for r in rows:
                r['split']='pixart_stored_scale_confirm400'
                content=z.read(f"{r['category']}/{r['filename']}.jpg")
                hashes.append(sha256(content).hexdigest())
                panels.install(Path(r['reference_image']),content)
        manifest=out/'confirm400.json'
        content=panels.json_bytes(rows)
        groups=panels.groups(rows)
        cells=Counter((r['category'],int(g)) for r,g in zip(rows,groups,strict=True))
        panels.check(len(set(hashes))==len(rows)==400 and len(cells)==100 and set(cells.values())=={4}, 'Broken balanced panel')
        info=dict(manifest=str(manifest.relative_to(ROOT)),manifest_sha256=sha256(content).hexdigest(),
                  n=len(rows),groups_sha256=panels.objhash(groups.tolist()),references_sha256=panels.objhash(hashes))
        evidence=dict(**info, inventory=inventory, exclusions=proof, metadata_sha256=spec['metadata_sha256'],
                      archive_sha256=spec['archive_sha256'], selection_salt=panels.SALT, excluded_lattice_confirm=pinned[LATTICE])
        panels.install(manifest,content,verify_only=saved is not None)
        panels.install(audit_path,panels.json_bytes(evidence),verify_only=saved is not None)
        pending.unlink(missing_ok=True)
        return rows,dict(**info,audit_sha256=panels.digest(audit_path))


if __name__=='__main__':
    print(prepare()[1])
