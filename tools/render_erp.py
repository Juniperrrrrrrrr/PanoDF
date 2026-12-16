"""Render archived test views from a trusted PanoDF checkpoint at 2880x1440."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',required=True,type=Path);p.add_argument('--checkpoint',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();r=a.run_dir.resolve();checkpoint=a.checkpoint or r/'run/checkpoints/final.pt';a.output.mkdir(parents=True,exist_ok=False)
 sys.path.insert(0,str(ROOT/'code/nerficg/src'));sys.path.insert(0,str(ROOT))
 import torch,numpy as np,Framework
 from PIL import Image
 from Implementations import Methods,Datasets
 Framework.setup(config_path=str(r/'config.yaml'),require_custom_config=True)
 import importlib
 importlib.import_module('Methods.PanoDF')
 from white_background import install
 install()
 from Datasets import RaRPano
 from Datasets.utils import loadImage
 def serial(filenames,scale_factor,num_threads,desc=''):
  values=[loadImage(f,scale_factor) for f in filenames];return [x[0] for x in values],[x[1] for x in values]
 RaRPano.loadImagesParallel=serial
 dataset=Datasets.getDataset('RaRPano',str(r/'dataset'));dataset.toDefaultDevice([])
 model=Methods.getModel('PanoDF',checkpoint=str(checkpoint));renderer=Methods.getRenderer('PanoDF',model=model);model.eval()
 with torch.no_grad():
  for camera in dataset.data['test']:
   image=renderer.renderImageTraining(dataset.camera.setProperties(camera.toDefaultDevice()),update_densification_info=False,use_distance_scaling=False)
   values=image.detach().cpu().numpy();assert values.shape==(3,1440,2880) and np.isfinite(values).all()
   Image.fromarray(np.rint(np.clip(values.transpose(1,2,0),0,1)*255).astype('uint8')).save(a.output/(Path(camera.image_name).stem+'.png'))
 print('ERP_COMPLETE',len(dataset.data['test']))
if __name__=='__main__':main()
