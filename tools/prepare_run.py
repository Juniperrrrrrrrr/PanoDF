"""Create a new portable run from the archived paper configuration and frame lists."""
from pathlib import Path
import argparse,hashlib,json,shutil
import yaml
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare(config_path,dataset_root,sam2_checkpoint,run_dir):
 config_path=Path(config_path).resolve();dataset_root=Path(dataset_root).resolve();sam2_checkpoint=Path(sam2_checkpoint).resolve();run_dir=Path(run_dir).resolve()
 if run_dir.exists():raise ValueError('Run directory already exists; choose a new path. No implicit overwrite or resume.')
 for p in [dataset_root/'reconstruction.json',dataset_root/'reconstruction.ply',sam2_checkpoint]:
  if not p.is_file():raise FileNotFoundError(p)
 key=config_path.stem;source=ROOT/'manifests'/key
 expected=json.loads((source/'input_sha256.json').read_text())
 for name,sha in expected.items():
  if digest(dataset_root/name)!=sha:raise ValueError('Initialization differs from the archived paper run: '+name)
 rows=json.loads((source/'split_manifest.json').read_text());cfg=yaml.safe_load(config_path.read_text());splits={part:[r['name'] for r in rows if r['split']==part] for part in ['train','test']}
 if not all(splits.values()) or set(splits['train'])&set(splits['test']):raise ValueError('Invalid archived split')
 for name in splits['train']+splits['test']:
  p=dataset_root/'images'/name
  with Image.open(p) as im:
   if im.size!=(2880,1440):raise ValueError(f'Expected native 2880x1440: {p}, got {im.size}')
 manifests={}
 for name,part in [('fusion_train.json','train'),('fusion_validation.json','validation')]:
  data=json.loads((source/name).read_text());assert data['split']==part
  data['images']=[str((dataset_root/p).resolve()) for p in data['images']];manifests[name]=data
 fit=set(manifests['fusion_train.json']['images']);val=set(manifests['fusion_validation.json']['images']);test={str((dataset_root/'images'/n).resolve()) for n in splits['test']}
 train={str((dataset_root/'images'/n).resolve()) for n in splits['train']}
 if fit&val or (fit|val)!=train or (fit|val)&test:raise ValueError('CNN fit/validation/test split differs from archived reconstruction split')
 hashes={p:digest(p) for p in fit|val}
 if len(set(hashes.values()))!=len(hashes):raise ValueError('Identical RGB bytes overlap CNN split entries')
 run_dir.mkdir(parents=True);(run_dir/'dataset').symlink_to(dataset_root,target_is_directory=True)
 shutil.copy2(source/'split_manifest.json',run_dir/'split_manifest.json')
 for name,data in manifests.items():(run_dir/name).write_text(json.dumps(data,indent=2)+'\n')
 cfg['DATASET']['PATH']=str(dataset_root);cfg['DATASET']['SPLIT_MANIFEST']=str(run_dir/'split_manifest.json');cfg['TRAINING']['PANO_SAM2_CHECKPOINT']=str(sam2_checkpoint);cfg['TRAINING']['PANO_FUSION_CHECKPOINT']=str(run_dir/'fusion/fusion.pt')
 (run_dir/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
 directions=cfg['TRAINING']['PANO_ROTATIONS'];pe=cfg['TRAINING']['PANO_POSITION_ENCODING'];meta=dict(scene=key,directions=directions,position_encoding=pe,seed=42,background='white',fusion_steps=1000,train_frames=len(splits['train']),test_frames=len(splits['test']),render_required=True,timer_scope='Original online render/SAM2/frozen CNN/mask supervision/backward/Gaussian optimization/densification; CUDA-synchronized 1000-step blocks',excluded='Independent CNN pretraining; initialization; fixed input feature cache; scalar progress/checkpoints/validation/final rendering',input_sha256={n:digest(dataset_root/n) for n in ['reconstruction.json','reconstruction.ply']})
 (run_dir/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
 print(run_dir)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--dataset-root',required=True);p.add_argument('--sam2-checkpoint',required=True);p.add_argument('--run-dir',required=True);a=p.parse_args();prepare(a.config,a.dataset_root,a.sam2_checkpoint,a.run_dir)
if __name__=='__main__':main()
