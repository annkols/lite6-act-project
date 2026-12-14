"""View a locally recorded episode, using the native Rerun executable directly."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
from task_settings import RECORDING

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=int, default=0)
    parser.add_argument('--repo-id', default=RECORDING['dataset_repo'])
    parser.add_argument('--root', type=Path)
    args = parser.parse_args()
    root = args.root or ROOT/'outputs/datasets'/args.repo_id.split('/')[-1]
    if not (root/'meta/info.json').is_file():
        parser.error(f'Local dataset not found: {root}')
    episodes = json.loads((root/'meta/info.json').read_text())['total_episodes']
    if not 0 <= args.episode < episodes:
        parser.error(f'--episode must be between 0 and {episodes-1}')
    spec = importlib.util.find_spec('rerun_cli')
    if spec is None or spec.origin is None:
        parser.error('Rerun is not installed in the project environment')
    binary_dir = Path(spec.origin).parent
    binary = binary_dir / ('rerun.exe' if os.name == 'nt' else 'rerun')
    if not binary.is_file():
        parser.error(f'Native Rerun executable not found: {binary}')
    # Prefer the real packaged binary over the broken uv-generated console shim.
    os.environ['PATH'] = str(binary_dir) + os.pathsep + os.environ.get('PATH', '')
    import rerun as rr
    original_init = rr.init

    def init_native_viewer(*init_args, **init_kwargs):
        spawn = init_kwargs.pop('spawn', False)
        blueprint = init_kwargs.get('default_blueprint')
        original_init(*init_args, spawn=False, **init_kwargs)
        if spawn:
            # Windows may prefer the shim beside python.exe even with a new PATH.
            # An explicit executable_path bypasses that lookup altogether.
            rr.spawn(executable_path=str(binary), default_blueprint=blueprint)

    rr.init = init_native_viewer
    print(f'Using native Rerun: {binary}', flush=True)
    if not (root/'meta/info.json').is_file():
        parser.error(f'Local dataset not found: {root}')
    sys.argv = ['lerobot_dataset_viz', '--repo-id', args.repo_id,
                '--root', str(root), '--episode-index', str(args.episode), '--num-workers', '0']
    runpy.run_module('lerobot.scripts.lerobot_dataset_viz', run_name='__main__')


if __name__ == '__main__':
    main()
