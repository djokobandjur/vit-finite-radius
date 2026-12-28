"""Stage recovered files in an isolated local workspace, never edit old outputs.
Local-only historical files may contain machine-specific paths; do not commit them.
"""
import argparse,hashlib,json,shutil,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
def write_new(p,b,h):
    if sha(b)!=h:raise ValueError(f'Digest mismatch: {p.name}')
    if p.exists():
        if sha(p.read_bytes())!=h:raise FileExistsError(f'Different existing file: {p}')
        return
    p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--archives',type=Path);a=ap.parse_args();root=a.workspace.resolve()
    if root==H or H in root.parents:raise ValueError('Use a separate workspace, outside this package')
    if root.exists() and not (root/'.finite_radius_local_workspace').is_file():raise ValueError('Workspace must be new or created by this script')
    root.mkdir(parents=True,exist_ok=True);(root/'.finite_radius_local_workspace').touch()
    for r in json.loads((H/'source_registry.json').read_text()):
        p=H/r['file'];dest=root/p.relative_to(H/'experiments');write_new(dest,p.read_bytes(),r['included_sha256'])
    pending=[]
    if a.archives:
        groups={}
        for r in json.loads((H/'local_only_sources.json').read_text()):groups.setdefault(r['archive'],[]).append(r)
        for ar,rows in groups.items():
            p=a.archives/ar
            if not p.is_file():pending.append(ar);continue
            needed={r['member']:r for r in rows}
            with tarfile.open(p,'r|gz') as t:
                for m in t:
                    if m.name in needed:
                        r=needed.pop(m.name);assert m.isfile();write_new(root/r['destination'],t.extractfile(m).read(),r['sha256'])
            pending.extend(needed)
    else:pending.append('Original archives not supplied; skipped local-only files')
    spec=json.loads((H/'external_inputs.json').read_text())
    for n,h in spec['e5a']['preflight_files'].items():
        p=root/'DECOUPLING_E5A_Preflight_v0.6'/n
        if not p.is_file() or sha(p.read_bytes())!=h:pending.append(f'E5-A pinned preflight: {n}')
    print(json.dumps({'workspace':str(root),'staged':True,'pending':pending,'gpu_ready':False,'note':'Additional original runtime, checkpoints, perturbation tensors and manifests still required. No GPU job launched.'},indent=2))
if __name__=='__main__':main()
