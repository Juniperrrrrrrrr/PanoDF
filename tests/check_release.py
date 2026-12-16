"""CPU checks for the archived fusion, reduction, config and source contracts."""
from pathlib import Path
import importlib.util,json,hashlib,sys
import torch,yaml
ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
fusion=load('release_fusion',ROOT/'code/nerficg/src/Methods/PanoDF/Fusion.py');losses=load('release_reductions',ROOT/'code/nerficg/src/Methods/PanoDF/CosineLosses.py')
for relative,expected in json.loads((ROOT/'docs/scientific_source_sha256.json').read_text()).items():assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected,relative
assert hashlib.sha256((ROOT/'tools/_vendor/evaluate.py').read_bytes()).hexdigest()=='de1ed5d4d5194688b96309596838b4fc6cf9d6481c920c9aa8a492a4951851db'
assert sum(p.numel() for p in fusion.FusionGate().parameters())==27009
r3=fusion.rotations(3,'cpu');r10=fusion.rotations(10,'cpu');assert torch.equal(r3,r10[:3])
for matrix in r10:assert torch.allclose(matrix@matrix.T,torch.eye(3),atol=1e-6)
for k in [1,3,10]:
 torch.manual_seed(42);features=torch.nn.functional.normalize(torch.randn(k,256,8,16),dim=1);gate=fusion.FusionGate();result,weights=fusion.fuse_views(features,fusion.rotations(k,'cpu'),256,'cnn',gate)
 assert result.shape==(256,8,16) and weights.shape==(k,1,8,16)
 assert torch.allclose(weights.sum(0),torch.ones_like(weights[0]),atol=1e-6)
 if k==1:assert torch.equal(weights,torch.ones_like(weights))
# A nontrivial gate can change its score with PE, but a singleton softmax
# must leave the fused feature unchanged and propagate zero gate gradient.
torch.manual_seed(17)
feature=torch.nn.functional.normalize(torch.randn(1,256,8,16),dim=1)
gate=fusion.FusionGate()
with torch.no_grad():gate.score.weight.normal_(std=.02)
position=fusion.geometry(8,16,256,'cpu')[None]
score_pe=gate(feature,position)
f_pe,w_pe=fusion.fuse_views(feature,fusion.rotations(1,'cpu'),256,'cnn',gate)
gate.position_encoding=False
score_nope=gate(feature,position)
f_nope,w_nope=fusion.fuse_views(feature,fusion.rotations(1,'cpu'),256,'cnn',gate)
assert not torch.equal(score_pe,score_nope), 'Fixture must actually exercise PE'
assert torch.equal(f_pe,f_nope) and torch.equal(w_pe,w_nope)
f_nope.sum().backward()
assert all(p.grad is not None and torch.count_nonzero(p.grad)==0 for p in gate.parameters())
assert fusion.geometry(8,16,256,'cpu').shape==(8,8,16)
assert losses.cosine_weighted_mean(torch.ones(3,8,16))==1
mask=torch.zeros(8,16);mask[:,0]=1
assert torch.isclose(losses.cosine_weighted_mean(mask),torch.tensor(1/16)), 'Full-grid normalization changed'
configs=list((ROOT/'configs/main').glob('*.yaml'))+list((ROOT/'configs/ablations').glob('*.yaml'));assert len(configs)==16
for p in configs:
 c=yaml.safe_load(p.read_text());assert c['DATASET']['BACKGROUND_COLOR']==[1.,1.,1.] and c['DATASET']['IMAGE_SCALE_FACTOR']==1.;assert c['TRAINING']['NUM_ITERATIONS']==30000 and c['GLOBAL']['RANDOM_SEED']==42
 assert c['TRAINING']['DENSIFY_START_ITERATION']==10000 and c['TRAINING']['DENSIFY_END_ITERATION']==20000
 folder=ROOT/'manifests'/p.stem;rows=json.loads((folder/'split_manifest.json').read_text());train={r['name'] for r in rows if r['split']=='train'};test={r['name'] for r in rows if r['split']=='test'};fit={Path(x).name for x in json.loads((folder/'fusion_train.json').read_text())['images']};val={Path(x).name for x in json.loads((folder/'fusion_validation.json').read_text())['images']};assert not(train&test or fit&val or (fit|val)&test);assert (fit|val)==train
print('PASS: source SHA, exact kernel, 16 configs/splits, fusion architecture/orientations/softmax/PE and full-grid reductions')
