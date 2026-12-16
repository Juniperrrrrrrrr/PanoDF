"""Check the published CUDA training dependencies without starting a training job."""
import argparse,importlib.util,inspect,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cuda',action='store_true');a=p.parse_args();import torch
 result={'python':sys.version.split()[0],'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'cuda_available':torch.cuda.is_available()}
 if a.cuda:
  assert sys.version_info[:2]==(3,11),'Paper runtime uses Python 3.11'
  assert torch.__version__.split('+')[0]=='2.5.1','Use the archived PyTorch 2.5.1 runtime'
  assert torch.cuda.is_available() and torch.version.cuda=='12.4','Need the actual CUDA 12.4 runtime and GPU'
  import torchvision,sam2,fused_ssim,simple_knn._C
  sys.path.insert(0,str(ROOT/'code/nerficg/src'))
  import Framework
  Framework.config=Framework.ConfigWrapper(GLOBAL=Framework.ConfigParameterList(DEFAULT_DEVICE=torch.device('cuda:0')))
  from CudaUtils.MortonEncoding import morton_encode
  from Methods.SPaGS.SPaGSCudaBackend import SPaGSRasterizer
  names=tuple(inspect.signature(fused_ssim.FusedSSIMMap.forward).parameters)
  assert names in [('ctx','C1','C2','img1','img2','padding','train','spatial_dims'),('ctx','C1','C2','img1','img2','padding','train'),('ctx','C1','C2','img1','img2','train')],names
  result['fused_ssim_interface']=names;result['CUDA_extensions_imported']=True
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
