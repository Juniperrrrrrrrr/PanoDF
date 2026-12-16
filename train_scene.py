from pathlib import Path
from datetime import datetime,timezone
import sys,time,json,os,hashlib,shutil
import argparse
parser=argparse.ArgumentParser(description='Run the archived PanoDF training and final ERP rendering pipeline.')
parser.add_argument('--run-dir',required=True,type=Path)
parser.add_argument('--smoke',action='store_true',help='Diagnostic only; not paper training or timing')
args=parser.parse_args()
B=Path(__file__).resolve().parent;r=args.run_dir.resolve()
smoke=args.smoke
sys.path.insert(0,str(B/'code/nerficg/src'))
import torch,numpy as np,Framework
from PIL import Image
from Implementations import Methods,Datasets
def stamp():return datetime.now(timezone.utc).isoformat()
def write(name,x):
 t=r/(name+'.tmp');t.write_text(json.dumps(x,indent=2));os.replace(t,r/name)
meta=json.loads((r/'provenance.json').read_text());process_start=time.perf_counter()
assert not (r/'TRAINING_COMPLETE').exists(),'Do not repeat complete training'
Framework.setup(config_path=str(r/'config.yaml'),require_custom_config=True)
import importlib as _importlib
_importlib.import_module('Methods.PanoDF')  # preserve Implementations.Methods binding
from white_background import install
install()
from Datasets import RaRPano
from Datasets.utils import loadImage
def serial(filenames,scale_factor,num_threads,desc=''):
 a=[loadImage(f,scale_factor) for f in filenames];return [v[0] for v in a],[v[1] for v in a]
RaRPano.loadImagesParallel=serial
Framework.config.DATASET.TO_DEVICE=False
d=Datasets.getDataset('RaRPano',str(r/'dataset'));rows=json.loads((r/'split_manifest.json').read_text())
for part in ['train','test']:
 assert [c.image_name for c in d.data[part]]==[x['name'] for x in rows if x['split']==part]
 for c in d.data[part]:assert (c.width,c.height)==(2880,1440)
assert torch.equal(d.camera.background_color.cpu(),torch.ones(3,device='cpu'))
d.toDefaultDevice([])
t=Methods.getTrainingInstance(method='PanoDF');assert t.model.num_iterations_trained==0
t.output_directory=t.model.output_directory=r/'run';t.robust.output_directory=str(r/'run');(r/'run').mkdir(exist_ok=True)
write('STATUS.json',{'stage':'initialization','time':stamp(),'iterations':0})
for cb in t.gatherCallbacks(-1):cb(t,0,d)
teacher=t.robust.teacher
assert teacher.base_teacher.encoder.training is False
assert not any(p.requires_grad for p in teacher.base_teacher.encoder.parameters())
assert teacher.gate.training is False and not any(p.requires_grad for p in teacher.gate.parameters())
assert teacher.options['mode']=='cnn'
fusion_payload=torch.load(r/'fusion/fusion.pt',map_location='cpu',weights_only=True)
assert fusion_payload['steps']==meta['fusion_steps'] and fusion_payload['config']==dict(rotations=meta['directions'],position_encoding=meta['position_encoding'])
assert fusion_payload['resolutions']==[256,512]
write('FUSION_LOADED_VERIFIED.json',{'steps':fusion_payload['steps'],'mode':'cnn','frozen':True,'sha256':hashlib.sha256((r/'fusion/fusion.pt').read_bytes()).hexdigest()})
# Fixed input features are preprocessing. Preserve the exact original CPU-half cache representation.
write('STATUS.json',{'stage':'input_feature_precompute','time':stamp(),'iterations':0})
device=t.model.gaussians.get_positions.device
for i,c in enumerate([] if smoke else d.data['train']):
 target=c.rgb.detach().to(device)
 t.robust.cache[i]={n:teacher.extract(target,n).cpu().half() for n in (256,512)}
 del target
 if (i+1)%20==0:print('PRECOMPUTE',i+1,len(d.data['train']),flush=True)
assert smoke or len(t.robust.cache)==len(d.data['train'])
torch.cuda.synchronize()
write('PREPROCESSING_COMPLETE.json',{'seconds':time.perf_counter()-process_start,'time':stamp(),'cached_train_frames':len(t.robust.cache),'resolutions':[256,512],'test_frames_cached':0,'sam2_encoder_only':True,'no_unused_sam_mask_or_memory_backbone_retained':True})
callbacks=t.gatherCallbacks(0)
names=[cb.__name__ for cb in callbacks]
allowed={'increaseSHDegree','trainingIteration','densify','resetOpacities','decayOpacities','recompute3DFilter','performOptimizerStep','importanceBasedPruning'}
assert set(names)<=allowed,names
write('CALLBACKS_VERIFIED.json',{'active_training_callbacks':names,'post_callbacks':[c.__name__ for c in t.gatherCallbacks(1)],'no_checkpoint_callbacks':not any('checkpoint' in n.lower() for n in names)})
steps=3 if smoke else 30000;block=3 if smoke else 1000;smoke_phases=[];seconds=0.;blocks=[];started=stamp()
for begin in range(0,steps,block):
 end=min(begin+block,steps);torch.cuda.synchronize();tic=time.perf_counter()
 for iteration in ([0,500,20000] if smoke else range(begin,end)):
  for cb in callbacks:
   if (cb.start_iteration is not None and iteration<cb.start_iteration) or (cb.end_iteration is not None and iteration>cb.end_iteration) or (cb.iteration_stride is not None and (iteration-(cb.start_iteration or 0))%cb.iteration_stride!=0):continue
   cb(t,iteration,d)
  if smoke:
   learner=t.robust.learner
   gradients=[p.grad for p in learner.network.parameters() if p.grad is not None] if learner else []
   assert all(torch.isfinite(g).all() for g in gradients)
   smoke_phases.append({'iteration':iteration,'mask_network_exists':learner is not None,'mask_gradient_norm':sum(float(g.abs().sum()) for g in gradients)})
  t.model.num_iterations_trained+=1
 torch.cuda.synchronize();elapsed=time.perf_counter()-tic;seconds+=elapsed
 blocks.append({'first_iteration':begin,'last_iteration':end-1,'seconds':elapsed})
 write('STATUS.json',{'stage':'smoke' if smoke else 'training','iterations':end,'training_seconds':seconds,'time':stamp(),'gaussians':len(t.model.gaussians.get_positions)})
 print('TRAINING',end,steps,'seconds',round(seconds,3),flush=True)
assert t.model.num_iterations_trained==steps
assert torch.isfinite(t.model.gaussians.get_positions).all(), 'Nonfinite trained Gaussian positions'
for key,value in teacher.gate.state_dict().items():
 assert torch.equal(value.detach().cpu(),fusion_payload['gate'][key].detach().cpu()), 'Frozen CNN weights changed'
record={'iterations':steps,'seconds':seconds,'started_utc':started,'ended_utc':stamp(),'timer':'time.perf_counter; CUDA synchronize at every block boundary; sum of blocks','scope':meta['timer_scope'],'excluded':meta['excluded'],'blocks':blocks,'gpu_name':torch.cuda.get_device_name(0),'cuda_device_visible':os.environ.get('CUDA_VISIBLE_DEVICES'),'port':os.environ.get('TIMING_PORT'),'seed':42,'directions':meta['directions'],'checkpoint_files_saved':0,'fusion_mode':'cnn','fusion_steps':meta['fusion_steps'],'fusion_checkpoint_sha256':hashlib.sha256((r/'fusion/fusion.pt').read_bytes()).hexdigest()}
write('smoke_complete.json' if smoke else 'training_complete.json',record)
if smoke:
 write('SMOKE_PHASES.json',{'phases':smoke_phases,'white_background':True,'fusion_mode':'cnn_scalar_scores_softmax','not_formal_results_or_timing':True})
 assert smoke_phases[1]['mask_network_exists'] and smoke_phases[1]['mask_gradient_norm']>0
 print('SMOKE_COMPLETE',flush=True);raise SystemExit()
(r/'TRAINING_COMPLETE').write_text(stamp())
# Final baking and ERP rendering occur after the timer has stopped.
torch.save({'iterations':steps,'network':{k:v.detach().cpu() for k,v in t.robust.learner.network.state_dict().items()},'seed':42},r/'final_mask.pt')
write('FROZEN_CNN_FINAL_VERIFIED.json',{'equal_to_pretraining':True,'steps':meta['fusion_steps'],'tensor_count':len(teacher.gate.state_dict())})
for cb in t.gatherCallbacks(1):cb(t,30000,d)
checkpoint=r/'run/checkpoints/final.pt';checkpoint.parent.mkdir(parents=True,exist_ok=True);t.model.save(checkpoint)
write('FINAL_CHECKPOINT.json',{'path':str(checkpoint),'sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'saved_after_timer':True,'iterations':t.model.num_iterations_trained})
if meta['render_required']:
 write('STATUS.json',{'stage':'rendering','iterations':30000,'training_seconds':seconds,'time':stamp()})
 out=r/'render/test_30000';out.mkdir(parents=True,exist_ok=True);t.model.eval();renderstart=time.perf_counter();hashes={}
 with torch.no_grad():
  for camera in d.data['test']:
   image=t.renderer.renderImageTraining(d.camera.setProperties(camera.toDefaultDevice()),update_densification_info=False,use_distance_scaling=False)
   a=image.detach().cpu().numpy();assert a.shape==(3,1440,2880) and np.isfinite(a).all()
   dest=out/(Path(camera.image_name).stem+'.png');Image.fromarray(np.rint(np.clip(a.transpose(1,2,0),0,1)*255).astype('uint8')).save(dest)
   hashes[dest.name]=hashlib.sha256(dest.read_bytes()).hexdigest();print('RENDERED',dest.name,flush=True)
 assert len(hashes)==meta['test_frames']
 write('rendering_complete.json',{'seconds':time.perf_counter()-renderstart,'frames':len(hashes),'resolution':[2880,1440],'sha256':hashes})
assert (r/'run/checkpoints/final.pt').is_file(),'Final checkpoint missing'
write('STATUS.json',{'stage':'complete','iterations':30000,'training_seconds':seconds,'time':stamp()})
(r/'COMPLETE').write_text(stamp())
print('COMPLETE',r.name,flush=True)
