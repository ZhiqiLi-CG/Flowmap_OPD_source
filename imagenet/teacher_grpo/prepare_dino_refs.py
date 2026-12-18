"""Use the FIRST num_ref training images/class in the same ordered shards as Inception refs."""
import argparse,glob,io,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from teacher_grpo.reward_suite import FrozenVision

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--out',required=True)
    p.add_argument('--dino-model',default='facebook/dinov2-small');p.add_argument('--num-classes',type=int,default=100)
    p.add_argument('--num-ref',type=int,default=50);p.add_argument('--max-shards',type=int,default=6)
    p.add_argument('--batch-size',type=int,default=24);p.add_argument('--allow-reward-download',action='store_true');a=p.parse_args()
    import numpy as np,pyarrow.parquet as pq
    from PIL import Image
    model=FrozenVision('dino',dino_model=a.dino_model,local_files_only=not a.allow_reward_download)
    shards=sorted(glob.glob(str(Path(a.data_dir)/'train-*.parquet')))[:a.max_shards]
    if not shards:raise ValueError('No train parquet shards')
    counts=[0]*a.num_classes;features=[[] for _ in counts];manifest=[]
    for shard in shards:
        offset=0
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=512,columns=['image','label']):
            images=[];labels=[]
            for i,(im,y) in enumerate(zip(batch.column('image').to_pylist(),batch.column('label').to_pylist())):
                if y>=a.num_classes or counts[y]>=a.num_ref:continue
                arr=np.asarray(Image.open(io.BytesIO(im['bytes'])).convert('RGB')).copy()
                if arr.shape!=(256,256,3):raise ValueError('Expected original ImageNet-256 images')
                images.append(torch.from_numpy(arr).permute(2,0,1).float()/255);labels.append(y);counts[y]+=1
                manifest.append({'shard':Path(shard).name,'row':offset+i,'label':y})
            offset+=len(batch)
            if images:
                fs=torch.cat([model(x.cuda()).cpu() for x in torch.stack(images).split(a.batch_size)])
                for y,f in zip(labels,fs):features[y].append(f)
            if min(counts)>=a.num_ref:break
        if min(counts)>=a.num_ref:break
    if min(counts)<a.num_ref:raise ValueError(f'Incomplete refs: minimum count {min(counts)}; increase --max-shards')
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(ref=torch.stack([torch.stack(f) for f in features]),ref_count=torch.tensor(counts),encoder=a.dino_model,
                    preprocessing='resize256-bicubic-centercrop224-imagenet',split='first training references; excludes subsequent heldout evaluation images',manifest=manifest),out)
    print('Saved',out,counts,flush=True)
if __name__=='__main__':main()
