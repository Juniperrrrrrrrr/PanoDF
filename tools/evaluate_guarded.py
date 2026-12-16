"""Strict front door to the unchanged numeric kernel; no automatic repairs or resizing.

Input: same jobs schema as _vendor/evaluate.py plus exactly the approved protocol.
Use --print-protocol to obtain the required contract. --validate-only checks inputs.
Perfect-image infinite PSNR remains an explicitly documented unsupported kernel edge.
"""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys
from PIL import Image

APPROVED_PROTOCOL={
    'version':'panodf_metric_v1','rgb_range':[0,1],'resolution':[2880,1440],
    'numeric_type':'float64','latitude':'cosine_pixel_centers',
    'mask_values':[0,255],'outside_region':'mask == 0','inside_region':'mask == 255',
    'ssim_window':[11,11],'ssim_sigma':1.5,'ssim_border':'BORDER_REFLECT',
    'ssim_order':'full_image_map_then_region_weighted_mean','mask_erosion':False,
    'resize':False,'frame_aggregation':'equal_mean_of_frame_metrics','scene_aggregation':'equal_mean_of_complete_scene_metrics'
}
KERNEL_SHA256='de1ed5d4d5194688b96309596838b4fc6cf9d6481c920c9aa8a492a4951851db'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(condition,message):
    if not condition:raise ValueError(message)
def validate_manifest(path,scene_manifests=None):
    path=Path(path).resolve();data=json.loads(path.read_text())
    require(data.get('protocol')==APPROVED_PROTOCOL,'Protocol metadata differs from the approved numeric contract; no silent reinterpretation')
    require(isinstance(data.get('jobs'),list) and data['jobs'],'No jobs supplied')
    keys=set();scene_sets={};checked=set()
    for job in data['jobs']:
        require(all(k in job for k in ['key','scene','group','label','frames']),'Incomplete job schema')
        require(isinstance(job['key'],str) and job['key'] not in ['','.','..'] and Path(job['key']).name==job['key'],'Unsafe output job key')
        require(job['key'] not in keys,'Duplicate job key');keys.add(job['key'])
        require(job['frames'],'Empty evaluation frames')
        names=set(job['frames']);require(job['scene'] not in scene_sets or names==scene_sets[job['scene']],'Methods of the same scene must use identical frames');scene_sets[job['scene']]=names
        sm=scene_manifests.get(job['scene']) if scene_manifests else None
        if sm:require(names==set(sm['evaluation']['frames']),'Evaluation frames differ from locked final test')
        for name,frame in job['frames'].items():
            require(set(frame)=={'gt','mask','render'},f'Expected GT, mask, render only: {name}')
            for kind,info in frame.items():
                require(set(info)=={'path','sha256'},f'Unexpected file fields: {kind}')
                fp=(path.parent/Path(info['path'])).resolve()
                require(fp.is_file(),f'Missing {kind}: {fp}');require(digest(fp)==info['sha256'],f'Changed {kind} SHA: {fp}')
                if sm and kind in ['gt','mask']:require(info['sha256']==sm['evaluation']['frames'][name][kind]['sha256'],f'{kind} is not current locked reference: {name}')
                if str(fp) not in checked:
                    with Image.open(fp) as im:
                        require(im.size==(2880,1440),f'Expected 2880x1440 {kind}, found {im.size}: {fp}')
                        if kind=='mask':
                            counts=im.convert('L').getcolors(256);require(counts is not None and {c for _,c in counts}=={0,255},f'Mask must contain both 0 and 255 only: {fp}')
                    checked.add(str(fp))
                info['path']=str(fp)
    return data
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',nargs='?');p.add_argument('output',nargs='?');p.add_argument('--bundle-root',help='Required to enforce final-test/GTmask membership for real scene evaluation');p.add_argument('--fixture-only',action='store_true',help='Explicitly permits non-dataset diagnostic fixtures, not real-scene result delivery');p.add_argument('--validate-only',action='store_true');p.add_argument('--print-protocol',action='store_true');a=p.parse_args()
    if a.print_protocol:print(json.dumps(APPROVED_PROTOCOL,ensure_ascii=False,indent=2));return
    p.error('manifest and new output directory required') if not a.manifest or not a.output else None
    require(a.bundle_root or a.fixture_only,'Real-scene evaluation requires --bundle-root; diagnostic fixtures must explicitly declare --fixture-only')
    kernel=Path(__file__).parent/'_vendor/evaluate.py';require(digest(kernel)==KERNEL_SHA256,'Frozen numeric kernel SHA changed')
    scenes=None
    if a.bundle_root:
        root=Path(a.bundle_root).resolve();catalog=json.loads((root/'DATASET_CATALOG.json').read_text());scenes={}
        for r in catalog['scenes']:
            mp=root/r['manifest'];require(digest(mp)==r['manifest_sha256'],'Scene manifest SHA changed');scenes[r['scene_id']]=json.loads(mp.read_text())
    data=validate_manifest(a.manifest,scenes)
    require(scenes is None or all(j['scene'] in scenes for j in data['jobs']),'Unknown scene; cannot bypass locked test membership')
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False)
    validated=out/'VALIDATED_MANIFEST.json';validated.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    (out/'GUARD_RECEIPT.json').write_text(json.dumps({'original_manifest_sha256':digest(a.manifest),'validated_manifest_sha256':digest(validated),'kernel_sha256':KERNEL_SHA256,'approved_protocol':APPROVED_PROTOCOL,'final_test_membership_enforced':scenes is not None,'no_resize_or_data_repair':True,'perfect_image_edge_policy':'infinite PSNR unsupported by unchanged kernel; no epsilon inserted'},ensure_ascii=False,indent=2)+'\n')
    if not a.validate_only:subprocess.run([sys.executable,str(kernel),str(validated),str(out/'metrics'),'--workers','1'],check=True)
    print('GUARDED_VALIDATION_OK',out)
if __name__=='__main__':main()
