"""Write the scene/patch lists of an existing train/val/test split to text files.

Run this on the machine that holds split_data/ so the exact split used for a
trained model can be committed (e.g. to splits/) and reproduced by others.

Example:
    python scripts/export_split.py --data_root split_data --season summer --out_dir splits
"""
import os
import sys
import argparse

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from dataset.dataset_decloud import CloudRemovalDataset, Seasons


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data_root', default='split_data', help='folder holding train/, val/ and test/')
    parser.add_argument('--season', default='summer', choices=['spring', 'summer', 'fall', 'winter'])
    parser.add_argument('--out_dir', default='splits', help='where <split>_<season>.txt files are written')
    args = parser.parse_args()

    season = Seasons[args.season.upper()].value
    os.makedirs(args.out_dir, exist_ok=True)
    for split in ('train', 'val', 'test'):
        base = os.path.join(args.data_root, split)
        if not os.path.isdir(base):
            print(f'skip {split}: {base} not found')
            continue
        samples = sorted(CloudRemovalDataset(base, season).samples)
        out = os.path.join(args.out_dir, f'{split}_{args.season}.txt')
        with open(out, 'w') as f:
            f.write('scene_id,patch_id\n')
            f.writelines(f'{s},{p}\n' for s, p in samples)
        scenes = len({s for s, _ in samples})
        print(f'{split}: {len(samples)} patches from {scenes} scenes -> {out}')


if __name__ == '__main__':
    main()
