"""Hash an A14B checkpoint once before a reproducible evaluation run."""
import argparse
import json
from pathlib import Path
from .a14b_v1_safety import checkpoint_manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError(f'Refusing to overwrite {args.output}')
    manifest=checkpoint_manifest(args.base)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as out: json.dump(manifest,out,indent=2); out.write('\n')
    print(f"Hashed {len(manifest['files'])} files into {args.output}")

if __name__=='__main__': main()
