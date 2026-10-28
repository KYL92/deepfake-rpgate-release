import json, os, sys
root = sys.argv[1]
comp = sys.argv[2] if len(sys.argv) > 2 else 'c23'  # c23 | c40 | raw
splits = {s: json.load(open(os.path.join(root, 'splits', f'{s}.json'))) for s in ('train','val','test')}
ids = {s: set(x for p in v for x in p) for s, v in splits.items()}
print({s: (len(v), len(ids[s])) for s, v in splits.items()}, 'pairs / unique ids')
print('id overlap train∩val', len(ids['train'] & ids['val']), 'train∩test', len(ids['train'] & ids['test']), 'val∩test', len(ids['val'] & ids['test']))
orig = set(f[:-4] for f in os.listdir(os.path.join(root, f'original_sequences/youtube/{comp}/videos')))
print('originals', len(orig), 'covered by splits', len(orig & (ids['train']|ids['val']|ids['test'])))
for m in ['Deepfakes','Face2Face','FaceSwap','NeuralTextures','FaceShifter']:
    fakes = set(f[:-4] for f in os.listdir(os.path.join(root, f'manipulated_sequences/{m}/{comp}/videos')))
    exp = set(f'{a}_{b}' for v in splits.values() for a, b in v) | set(f'{b}_{a}' for v in splits.values() for a, b in v)
    # every fake a_b must have a and b in the same split
    bad = [f for f in fakes if len({s for s in ids if f.split('_')[0] in ids[s]} | {s for s in ids if f.split('_')[1] in ids[s]}) != 1]
    print(f'{m}: fakes={len(fakes)} expected-from-pairs={len(exp)} missing={len(exp-fakes)} extra={len(fakes-exp)} cross-split={len(bad)}')
