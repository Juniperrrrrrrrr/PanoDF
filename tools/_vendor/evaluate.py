from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse, hashlib, json, os
import numpy as np
import cv2
from PIL import Image

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def scene_work(args):
    scene, jobs, outdir, manifest_sha, protocol, code_sha = args
    cv2.setNumThreads(1)
    out = Path(outdir);out.mkdir(parents=True, exist_ok=True)
    active, results = [], []
    for j in jobs:
        p = out / (j['key'] + '.json')
        if p.exists():
            d = json.loads(p.read_text())
            assert d['manifest_sha256'] == manifest_sha and d['code_sha256'] == code_sha
            for frame in j['frames'].values():
                for f in frame.values():assert digest(f['path']) == f['sha256']
            results.append(d['summary'])
        else:active.append(j)
    if not active:return results
    names = sorted(active[0]['frames'])
    assert all(sorted(j['frames']) == names for j in active)
    rows = {j['key']: [] for j in active}
    h, w = 1440, 2880
    weights = np.cos(np.pi * (np.arange(h, dtype=np.float64) + .5 - h/2)/h)[:, None]
    den = float(weights.sum()*w)
    def blur(v):return cv2.GaussianBlur(v, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
    for n in names:
        reference = active[0]['frames'][n]
        for kind in ['gt', 'mask']:assert digest(reference[kind]['path']) == reference[kind]['sha256']
        with Image.open(reference['gt']['path']) as im:
            assert im.size == (w, h)
            a = np.asarray(im.convert('RGB'), dtype=np.float64)/255
        with Image.open(reference['mask']['path']) as im:
            assert im.size == (w, h)
            raw = np.asarray(im.convert('L'));assert set(np.unique(raw)) <= {0, 255}
            mask = raw > 0
        inside = weights * mask
        outside = weights * (~mask)
        di, do = float(inside.sum()), float(outside.sum())
        assert di > 0 and do > 0 and abs(di + do - den) < 1e-7
        ma = blur(a);va = blur(a*a) - ma*ma
        for j in active:
            frame = j['frames'][n]
            for kind in ['gt', 'mask']:assert frame[kind]['sha256'] == reference[kind]['sha256']
            assert digest(frame['render']['path']) == frame['render']['sha256']
            with Image.open(frame['render']['path']) as im:
                assert im.size == (w, h)
                b = np.asarray(im.convert('RGB'), dtype=np.float64)/255
            err = ((a-b)**2).mean(2)
            mb = blur(b);vb = blur(b*b) - mb*mb;cov = blur(a*b) - ma*mb
            sm = ((2*ma*mb + .01**2)*(2*cov + .03**2)/((ma*ma + mb*mb + .01**2)*(va + vb + .03**2))).mean(2)
            mse_o, mse_i, mse_f = float((err*outside).sum()/do), float((err*inside).sum()/di), float((err*weights).sum()/den)
            ssim_o, ssim_i, ssim_f = float((sm*outside).sum()/do), float((sm*inside).sum()/di), float((sm*weights).sum()/den)
            assert abs(mse_o*do + mse_i*di - mse_f*den) < 1e-7
            assert abs(ssim_o*do + ssim_i*di - ssim_f*den) < 1e-6
            row = {'frame': n, 'outside_ws_psnr': float(-10*np.log10(mse_o)), 'outside_ws_ssim': ssim_o,
                   'inside_ws_psnr': float(-10*np.log10(mse_i)), 'inside_ws_ssim': ssim_i,
                   'original_full_ws_psnr': float(-10*np.log10(mse_f)), 'original_full_ws_ssim': ssim_f,
                   'outside_weight_sum': do, 'inside_weight_sum': di, 'outside_pixels': int((~mask).sum()), 'inside_pixels': int(mask.sum()),
                   'outside_mse': mse_o, 'inside_mse': mse_i, 'full_mse': mse_f, 'sha256': {k: v['sha256'] for k,v in frame.items()}}
            assert all(np.isfinite(row[k]) for k in ['outside_ws_psnr', 'outside_ws_ssim', 'inside_ws_psnr', 'inside_ws_ssim'])
            rows[j['key']].append(row)
    for j in active:
        fs = rows[j['key']]
        fields = ['outside_ws_psnr', 'outside_ws_ssim', 'inside_ws_psnr', 'inside_ws_ssim', 'original_full_ws_psnr', 'original_full_ws_ssim']
        summary = {k:j[k] for k in ['key','scene','group','label']}
        summary.update(frames=len(fs), **{k:float(np.mean([f[k] for f in fs])) for k in fields})
        result = {'summary':summary,'frames':fs,'protocol':protocol,'manifest_sha256':manifest_sha,'code_sha256':code_sha,'computed_utc':datetime.now(timezone.utc).isoformat()}
        (out/(j['key']+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print('COMPLETED',j['key'],summary['outside_ws_psnr'],summary['outside_ws_ssim'],flush=True)
        results.append(summary)
    return results

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('output');p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    manifest=Path(args.manifest);data=json.loads(manifest.read_text());out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    grouped={}
    for j in data['jobs']:grouped.setdefault(j['scene'],[]).append(j)
    sources=[(s,j,str(out),digest(manifest),data['protocol'],digest(__file__)) for s,j in grouped.items()]
    summaries=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(scene_work,x) for x in sources]
        for f in as_completed(futures):summaries.extend(f.result())
    assert len(summaries)==len(data['jobs'])
    (out/'RESULTS.json').write_text(json.dumps({'protocol':data['protocol'],'scenes':summaries,'manifest_sha256':digest(manifest),'code_sha256':digest(__file__)},ensure_ascii=False,indent=2))
    print('ALL_COMPLETE',len(summaries),'scenes',len(grouped),flush=True)
