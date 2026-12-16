"""Expose a verified standard-bundle scene in the unchanged RaRPano loader layout."""
from pathlib import Path
import argparse,json,hashlib,shutil

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle-root',required=True,type=Path);p.add_argument('--scene',required=True);p.add_argument('--output',required=True,type=Path);p.add_argument('--copy-images',action='store_true');a=p.parse_args();root=a.bundle_root.resolve();catalog=json.loads((root/'DATASET_CATALOG.json').read_text());entries=[x for x in catalog['scenes'] if x['scene_id']==a.scene]
 if len(entries)!=1:raise ValueError('Unknown scene or duplicate catalog entry')
 mp=root/entries[0]['manifest'];assert digest(mp)==entries[0]['manifest_sha256'],'Scene manifest changed';scene=mp.parent
 manifest=json.loads(mp.read_text())
 for name,expected in manifest['initialization']['files_sha256'].items():
  if digest(scene/'initialization'/name)!=expected:raise ValueError('Changed initialization: '+name)
 for name,expected in manifest['observations']['image_sha256'].items():
  if digest(scene/'observations/images'/name)!=expected:raise ValueError('Changed observation: '+name)
 a.output.mkdir(parents=True,exist_ok=False)
 for name in ['reconstruction.json','reconstruction.ply','split_manifest.json']:shutil.copy2(scene/'initialization'/name,a.output/name)
 if a.copy_images:shutil.copytree(scene/'observations/images',a.output/'images')
 else:(a.output/'images').symlink_to((scene/'observations/images').resolve(),target_is_directory=True)
 print(a.output.resolve())
if __name__=='__main__':main()
