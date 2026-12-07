"""Prepare and safely resume exact fused FLUX groups from original BF16 captures."""
import argparse,hashlib,json
from pathlib import Path
from blackwell_quant.flux_fused import prepare_flux_groups,flux_group_specs


def signatures(directory, names):
    result={}
    for name in sorted(names):
        path=directory/(name+'.pt');stat=path.stat()
        result[name]={'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args();source,output=Path(a.source),Path(a.output)
    specs=flux_group_specs()
    request={'source':str(source.resolve()),'inputs':signatures(source,{n for _,names,_ in specs for n in names}),
             'implementation_sha256':hashlib.sha256(Path('src/blackwell_quant/flux_fused.py').read_bytes()).hexdigest()}
    manifest_path=output/'manifest.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text())
        if old.get('preparation_request')==request:
            try:actual=signatures(output,{n for n,_,_ in specs})
            except FileNotFoundError:actual=None
            if actual==old.get('output_signatures'):
                print('SKIP verified complete fused groups',output,flush=True);return
    manifest=prepare_flux_groups(source,output)
    summary=json.loads(manifest_path.read_text())
    summary.update(preparation_request=request,output_signatures=signatures(output,{n for n,_,_ in specs}))
    tmp=manifest_path.with_suffix('.json.tmp');tmp.write_text(json.dumps(summary,indent=2));tmp.replace(manifest_path)
    print(f'Prepared {len(manifest)} fused groups in {output}',flush=True)

if __name__=='__main__':main()
