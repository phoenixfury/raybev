#!/usr/bin/env python3
"""Package portable shape-experiment code/assets; no data or trained weights."""
import argparse
import hashlib
import io
from pathlib import Path
import tarfile

PROJECT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=PROJECT/'release_bundles/raybev_v10_medium_v7_shapes.tar.gz')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Refusing to overwrite an existing bundle: '+str(args.output))
    files=list((PROJECT/'raybev').rglob('*.py'))
    files += [PROJECT/'scripts'/name for name in (
        'train_yolo_rosa_sparse.py','train_combined_rosa_ddp.py',
        'launch_v8_heading_heavy.sh','launch_v10_controlled.sh','launch_v10_v7.sh',
        'launch_v10_v7_shapes.sh','verify_v10_v7_shapes.py','README_v10_v7_shapes.md')]
    files += [PROJECT/'analysis/v10_manual_review_v7'/name for name in (
        'input_contract.json','initialization_audit.json','control_initialization.pt',
        'shapes_initialization.pt','tram_tracks.json')]
    files += [PROJECT/'analysis/v10_v7_shapes'/name for name in ('experiment.json','ROSA_vs_RayBEV.md')]
    files=sorted(set(files))
    for path in files:
        if not path.is_file():raise FileNotFoundError(path)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    manifest=''.join(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+path.relative_to(PROJECT).as_posix()+'\n' for path in files)
    with tarfile.open(args.output,'w:gz') as archive:
        for path in files:archive.add(path,arcname=path.relative_to(PROJECT).as_posix(),recursive=False)
        content=manifest.encode();info=tarfile.TarInfo('SHA256SUMS_v10_v7_shapes.txt');info.size=len(content)
        archive.addfile(info,io.BytesIO(content))
    print(str(args.output));print('Files:',len(files),'Bytes:',args.output.stat().st_size)


if __name__=='__main__':main()
