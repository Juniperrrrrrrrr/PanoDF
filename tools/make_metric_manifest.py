"""Make a new guarded-metric manifest from exact locked test IDs, GT and masks."""
from pathlib import Path
import argparse,json
from evaluate_guarded import APPROVED_PROTOCOL,digest,require

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle-root',default=str(Path(__file__).resolve().parents[1]));p.add_argument('--scene',required=True);p.add_argument('--renders',required=True);p.add_argument('--label',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();root=Path(a.bundle_root).resolve();catalog=json.loads((root/'DATASET_CATALOG.json').read_text())
    entries=[e for e in catalog['scenes'] if e['scene_id']==a.scene];require(len(entries)==1,'Unknown scene')
    e=entries[0];mp=root/e['manifest'];require(digest(mp)==e['manifest_sha256'],'Changed scene manifest');m=json.loads(mp.read_text());scene=mp.parent
    renders=Path(a.renders).resolve();expected={n+'.png' for n in m['evaluation']['frames']};actual={f.name for f in renders.iterdir() if f.is_file() and f.suffix.lower() in ['.png','.jpg','.jpeg']}
    require(actual==expected,'Render filenames must match the complete final-test list exactly; no inferred renumbering, partial results or extra images')
    frames={}
    for n,record in m['evaluation']['frames'].items():
        row={}
        for kind in ['gt','mask']:
            q=(scene/record[kind]['path']).resolve();require(digest(q)==record[kind]['sha256'],'Current GT/mask differs from lock');row[kind]={'path':str(q),'sha256':record[kind]['sha256']}
        q=renders/(n+'.png');row['render']={'path':str(q),'sha256':digest(q)};frames[n]=row
    output=Path(a.output).resolve();require(not output.exists(),'Refuse to overwrite an existing manifest');output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({'protocol':APPROVED_PROTOCOL,'jobs':[{'key':a.scene,'scene':a.scene,'group':m['group'],'label':a.label,'frames':frames}]},ensure_ascii=False,indent=2)+'\n');print(output)
if __name__=='__main__':main()
