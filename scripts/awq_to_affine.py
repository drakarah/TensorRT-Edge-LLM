"""AWQ (gemm layout, real zero points) -> tensors for Int4AffineGroupwiseGemmPlugin, written as extra shards of a derived checkpoint.

For every AWQ linear <p> (qweight [K, N/8], qzeros [K/g, N/8], scales [K/g, N], nibble order 0,2,4,6,1,3,5,7 along N), w = (q - z) * s:
  <p>.affine_qweight  int8 [rows, 512]   cuteDSL fragment buffer holding the RAW nibbles q (the kernel subtracts 8)
  <p>.affine_scales   fp16 [K/64, N]     the scales repeated for the plugin's group size of 64 (the checkpoint has 128)
  <p>.affine_bias     fp16 [K/64, N]     bias_prime = (8 - z) * s   (the kernel evaluates fma(q - 8, scale, bias_prime))
usage: awq_to_affine.py AWQ_DIR OUT_DIR   (OUT_DIR gets affine-0000N.safetensors and the merged model.safetensors.index.json; sources are linked)"""
import json, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from experimental.builder.weight_packing import int4 as int4_pack

awq, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
idx = json.load(open(f'{awq}/model.safetensors.index.json'))
wm = idx['weight_map']
ORDER = (0, 2, 4, 6, 1, 3, 5, 7)

class Reader:
    def __init__(self): self.h = {}
    def open(self, f):
        if f not in self.h:
            fh = open(f'{awq}/{f}', 'rb'); n = struct.unpack('<Q', fh.read(8))[0]
            self.h[f] = (fh, 8 + n, json.loads(fh.read(n)))
        return self.h[f]
    def get(self, key, dt):
        fh, off, hdr = self.open(wm[key]); t = hdr[key]; a, b = t['data_offsets']
        fh.seek(off + a); return np.frombuffer(fh.read(b - a), dtype=dt).reshape(t['shape'])
R = Reader()

def writer(path):
    return {'path': path, 'tensors': {}, 'bytes': 0}
def flush(w):
    meta = {}; off = 0
    for k, (dt, a) in w['tensors'].items():
        meta[k] = {'dtype': dt, 'shape': list(a.shape), 'data_offsets': [off, off + a.nbytes]}; off += a.nbytes
    h = json.dumps(meta).encode(); h += b' ' * (-len(h) % 8)
    with open(w['path'], 'wb') as f:
        f.write(struct.pack('<Q', len(h))); f.write(h)
        for dt, a in w['tensors'].values(): f.write(np.ascontiguousarray(a).tobytes())

bases = sorted({k[:-len('.qweight')] for k in wm if k.endswith('.qweight') and 'embed_tokens' not in k and not k.startswith('model.visual')})
print(len(bases), 'AWQ linears', flush=True)
new_map = {}; shard_no = 0; w = writer(f'{out}/affine-{shard_no:05d}.safetensors'); name = f'affine-{shard_no:05d}.safetensors'
for i, b in enumerate(bases):
    qw = R.get(b + '.qweight', np.int32); qz = R.get(b + '.qzeros', np.int32); sc = R.get(b + '.scales', np.float16)
    K, n8 = qw.shape; N = n8 * 8; G = qz.shape[0]; g = K // G
    nib = np.empty((K, N), np.uint8); zer = np.empty((G, N), np.uint8)
    for bit, ch in enumerate(ORDER):
        nib[:, ch::8] = (qw >> (4 * bit)) & 0xF
        zer[:, ch::8] = (qz >> (4 * bit)) & 0xF
    assert g in (64, 128), g
    rep = g // 64
    scales64 = np.repeat(sc, rep, axis=0)                                   # [K/64, N]
    bias = ((8.0 - np.repeat(zer, rep, axis=0).astype(np.float32)) * scales64.astype(np.float32)).astype(np.float16)
    frag = int4_pack._pack_for_gemm(np.ascontiguousarray(nib.T), 2)           # raw nibbles, [N, K] -> fragment buffer
    frag = np.ascontiguousarray(frag).view(np.int8) if frag.dtype != np.int8 else frag
    for suffix, dt, arr in (('affine_qweight', 'I8', frag), ('affine_scales', 'F16', scales64), ('affine_bias', 'F16', bias)):
        w['tensors'][f'{b}.{suffix}'] = (dt, arr); w['bytes'] += arr.nbytes; new_map[f'{b}.{suffix}'] = name
    if w['bytes'] > 1_300_000_000:
        flush(w); shard_no += 1; w = writer(f'{out}/affine-{shard_no:05d}.safetensors'); name = f'affine-{shard_no:05d}.safetensors'
    if i % 20 == 0: print(i, b, frag.shape, frag.dtype, scales64.shape, flush=True)
flush(w)
merged = dict(wm); merged.update(new_map)
json.dump({'metadata': idx.get('metadata', {}), 'weight_map': merged}, open(f'{out}/model.safetensors.index.json', 'w'))
print('done', len(new_map), 'tensors in', shard_no + 1, 'shards')
