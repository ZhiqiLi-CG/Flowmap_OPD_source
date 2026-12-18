"""Frozen image rewards and set rewards; ImageNet labels use the canonical 1000-class order."""
import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from teacher_grpo.diversity_reward import individual_rewards
KINDS=('mmd','mmd_rbf','gpmi','classifier','classifier_margin','dino_prototype','dino_mahalanobis','recall','classifier_diversity')

def classifier_scores(logits,labels,margin=False):
    logits=logits.float(); target=logits.gather(1,labels[:,None]).squeeze(1)
    if margin:
        other=logits-target[:,None];other.scatter_(1,labels[:,None],-torch.inf)
        return -other.logsumexp(1)
    return logits.log_softmax(1).gather(1,labels[:,None]).squeeze(1)

def pairwise_diversity(features):
    z=F.normalize(features.float(),dim=-1);n=len(z)
    if n<2:raise ValueError('Diversity requires at least two samples')
    d=(1-z@z.T).clamp_min(0);d.fill_diagonal_(0)
    return d.sum()/(n*(n-1))

def diversity_contributions(features):
    n=len(features)
    if n<3:raise ValueError('Leave-one-out diversity requires at least three samples')
    full=pairwise_diversity(features)
    return torch.stack([full-pairwise_diversity(torch.cat((features[:i],features[i+1:]))) for i in range(n)]),full

def manifold_recall(generated,reference,k=3):
    """Fraction of real features covered by generated kNN balls; radii recomputed after removal."""
    if len(generated)<=k:raise ValueError('Generated set must contain more than recall-k samples')
    d=torch.cdist(generated.double(),generated.double());d.fill_diagonal_(torch.inf)
    radii=d.kthvalue(k,dim=1).values
    return (torch.cdist(reference.double(),generated.double())<=radii[None]).any(1).double().mean()

def recall_contributions(generated,reference,k=3):
    if len(generated)<=k+1:raise ValueError('Leave-one-out recall requires group_size >= recall_k+2')
    full=manifold_recall(generated,reference,k)
    return torch.stack([full-manifold_recall(torch.cat((generated[:i],generated[i+1:])),reference,k) for i in range(len(generated))]).float(),full

def prototype_statistics(ref,shrinkage=.1):
    if not 0<shrinkage<=1:raise ValueError('Covariance shrinkage must be in (0,1]')
    z=F.normalize(ref.double(),dim=-1);mu=z.mean(0);centered=z-mu
    cov=centered.T@centered/max(len(z)-1,1);scale=cov.diagonal().mean().clamp_min(1e-8)
    cov=(1-shrinkage)*cov+shrinkage*scale*torch.eye(z.shape[1],device=z.device,dtype=z.dtype)
    return mu.float(),torch.linalg.cholesky(cov).float()

def prototype_scores(features,mu,chol=None):
    z=F.normalize(features.float(),dim=-1)
    if chol is None:return z@F.normalize(mu.float(),dim=-1)
    delta=z-mu
    whitened=torch.linalg.solve_triangular(chol,delta.T,upper=False)
    return -whitened.square().sum(0)/z.shape[-1]

class FrozenVision:
    def __init__(self,kind,device='cuda',classifier_weights=None,dino_model='facebook/dinov2-small',local_files_only=True):
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode
        self.kind=kind
        if kind=='classifier':
            from torchvision.models import convnext_base,ConvNeXt_Base_Weights
            weights=ConvNeXt_Base_Weights.IMAGENET1K_V1
            self.model=convnext_base(weights=None if classifier_weights else weights)
            if classifier_weights:self.model.load_state_dict(torch.load(classifier_weights,map_location='cpu',weights_only=True))
            self.transform=weights.transforms();self.identity='convnext_base.IMAGENET1K_V1'
        else:
            from transformers import AutoModel
            self.model=AutoModel.from_pretrained(dino_model,local_files_only=local_files_only)
            self.transform=transforms.Compose([transforms.Resize(256,interpolation=InterpolationMode.BICUBIC,antialias=True),transforms.CenterCrop(224),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
            self.identity=str(dino_model)
        self.model=self.model.to(device).eval().requires_grad_(False)
    @torch.no_grad()
    def __call__(self,images):
        images=images.float()
        if not torch.isfinite(images).all() or images.min()<0 or images.max()>1:raise ValueError('Reward input must be finite RGB in [0,1]')
        x=self.transform(images)
        return self.model(x) if self.kind=='classifier' else self.model(pixel_values=x).last_hidden_state[:,0]

class RewardSuite:
    def __init__(self,args,inception,refs,device='cuda'):
        self.args=args;self.kind=args.reward;self.inception=inception;self.refs=refs
        if self.kind not in KINDS:raise ValueError(self.kind)
        self.classifier=FrozenVision('classifier',device,args.classifier_weights) if self.kind.startswith('classifier') else None
        self.dino=FrozenVision('dino',device,dino_model=args.dino_model,local_files_only=not args.allow_reward_download) if self.kind.startswith('dino') or self.kind=='classifier_diversity' else None
        self.stats={};self.bank=None
        if self.kind=='classifier_diversity' and args.diversity_beta<0:raise ValueError('diversity_beta must be nonnegative')
        if self.kind.startswith('dino'):
            if not args.dino_bank:raise ValueError('DINO prototype rewards require --dino-bank built from training-reference images')
            self.bank=torch.load(args.dino_bank,map_location=device,weights_only=False)
            if self.bank['encoder']!=args.dino_model or self.bank['preprocessing']!='resize256-bicubic-centercrop224-imagenet':raise ValueError('DINO bank encoder/preprocessing differs from reward encoder')
        if self.kind=='recall' and args.group_size<args.recall_k+2:raise ValueError('Recall requires group_size >= recall_k+2')
    @torch.no_grad()
    def encode(self,images,labels):
        out={}
        if self.classifier:
            logits=self.classifier(images);out['cls']=classifier_scores(logits,labels,self.kind=='classifier_margin')
            out['cls_logprob']=classifier_scores(logits,labels);out['cls_accuracy']=(logits.argmax(1)==labels).float()
            out['cls_confidence']=out['cls_logprob'].exp()
        if self.dino:out['dino']=self.dino(images)
        if self.kind in ('mmd','mmd_rbf','gpmi','recall'):out['inception']=self.inception(images)
        return out
    @torch.no_grad()
    def score(self,encoded,labels,generator):
        if len(labels)==0 or len(labels)%self.args.group_size:raise ValueError('Rewards require complete nonempty class groups')
        out=torch.empty(len(labels),device=labels.device);fulls=[];components=[]
        for start in range(0,len(labels),self.args.group_size):
            sl=slice(start,start+self.args.group_size);y=int(labels[start])
            if not (labels[sl]==y).all():raise ValueError('Reward groups must contain a single class')
            if self.kind in ('mmd','mmd_rbf','gpmi'):
                values,full=individual_rewards(encoded['inception'][sl],self.refs[y],self.kind,self.args.reward_set_size,generator,rbf_scale=self.args.rbf_bandwidth_scale)
            elif self.kind=='recall':values,full=recall_contributions(encoded['inception'][sl],self.refs[y],self.args.recall_k)
            elif self.kind.startswith('dino'):
                if y not in self.stats:
                    if int(self.bank['ref_count'][y])<self.args.num_ref:raise ValueError(f'Insufficient training reference features for class {y}')
                    self.stats[y]=prototype_statistics(self.bank['ref'][y,:self.args.num_ref],self.args.cov_shrinkage)
                mu,chol=self.stats[y];values=prototype_scores(encoded['dino'][sl],mu,chol if self.kind=='dino_mahalanobis' else None);full=values.mean()
            else:
                values=encoded['cls'][sl].clone();full=values.mean()
                if self.kind=='classifier_diversity':
                    contribution,div=diversity_contributions(encoded['dino'][sl]);values+=self.args.diversity_beta*contribution;full+=self.args.diversity_beta*div;components.append(float(div))
            out[sl]=values;fulls.append(float(full))
        if not torch.isfinite(out).all():raise RuntimeError('Nonfinite reward')
        metrics={'reward_objective':sum(fulls)/len(fulls),'reward_std':float(out.std()),'reward_zero_fraction':float((out==0).float().mean())}
        for key in ('cls_accuracy','cls_confidence','cls_logprob'):
            if key in encoded:metrics[key]=float(encoded[key].mean())
        if components:metrics['dino_pairwise_diversity']=sum(components)/len(components)
        return out,metrics

def add_reward_arguments(parser):
    parser.add_argument('--reward',choices=KINDS,default='mmd')
    parser.add_argument('--classifier-weights',default=None,help='Local torchvision ConvNeXt-Base IMAGENET1K_V1 state dict')
    parser.add_argument('--dino-model',default='facebook/dinov2-small',help='HF model identifier or local pretrained directory')
    parser.add_argument('--dino-bank',default=None)
    parser.add_argument('--allow-reward-download',action='store_true')
    parser.add_argument('--recall-k',type=int,default=3)
    parser.add_argument('--cov-shrinkage',type=float,default=.1)
    parser.add_argument('--diversity-beta',type=float,default=1.)

class EvaluationFeatures:
    """Observe exactly the images used for FID; class-major order matches generate_features."""
    def __init__(self,inception,suite,labels,batch_size=24):
        self.inception=inception;self.suite=suite;self.labels=labels;self.offset=0;self.parts=[];self.batch_size=batch_size
    def __call__(self,images):
        ys=self.labels[self.offset:self.offset+len(images)];self.offset+=len(images)
        if len(ys)!=len(images):raise RuntimeError('Evaluation label/image count mismatch')
        for x,y in zip(images.split(self.batch_size),ys.split(self.batch_size)):
            self.parts.append(self.suite.encode(x,y))
        return self.inception(images)
    def summary(self):
        if self.offset!=len(self.labels):raise RuntimeError('Incomplete reward evaluation')
        encoded={k:torch.cat([p[k] for p in self.parts]) for k in self.parts[0]}
        out={k:float(encoded[k].mean()) for k in ('cls_accuracy','cls_confidence','cls_logprob') if k in encoded}
        if self.suite.kind.startswith('dino'):
            values=[]
            for y in self.labels.unique().tolist():
                if y not in self.suite.stats:
                    bank=self.suite.bank
                    if int(bank['ref_count'][y])<self.suite.args.num_ref:raise ValueError('Missing DINO class references')
                    self.suite.stats[y]=prototype_statistics(bank['ref'][y,:self.suite.args.num_ref],self.suite.args.cov_shrinkage)
                mu,chol=self.suite.stats[y]
                values.append(prototype_scores(encoded['dino'][self.labels==y],mu,chol if self.suite.kind=='dino_mahalanobis' else None))
            out['prototype_score']=float(torch.cat(values).mean())
        if self.suite.kind=='classifier_diversity':out['dino_pairwise_diversity']=float(torch.stack([pairwise_diversity(encoded['dino'][self.labels==y]) for y in self.labels.unique()]).mean())
        return {'reward_'+k:v for k,v in out.items()}

def reward_asset_fingerprint(args):
    """Detect changed frozen assets when resuming, even if their paths are unchanged."""
    paths=[]
    if args.reward.startswith('classifier') and args.classifier_weights:paths.append(Path(args.classifier_weights))
    if args.reward.startswith('dino') or args.reward=='classifier_diversity':
        root=Path(args.dino_model)
        if root.is_dir():paths+=sorted(root.glob('*.safetensors'))+sorted(root.glob('*.bin'))+[root/'config.json']
        if args.reward.startswith('dino'):paths.append(Path(args.dino_bank))
    records={}
    for path in paths:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
        records[str(path)]=h.hexdigest()
    return records
