"""Fit and evaluate supervised family and optional prototype visual recognition heads.
All hyperparameters and rejection policy selected exclusively with validation split.
Reported crop metrics are not end-to-end detection metrics.
"""
import argparse,collections,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
MODELS=Path(__file__).resolve().parents[1]/"models"
def softmax(a):
    a=a-a.max(1,keepdims=True);e=np.exp(a);return e/e.sum(1,keepdims=True)
def proto_scores(x,r,ri,n):
    s=x@r.T*.5
    v=[]
    for i in range(n):
        p=s[:,ri==i]
        k=min(3,p.shape[1])
        v.append(np.partition(p,-k,axis=1)[:,-k:].mean(1))
    return softmax(np.column_stack(v)*30)
def make_bank(x,y,meta,classes):
    # Farthest-first centres ensure multiple package appearances, not 96 duplicate products.
    rr=[];ii=[];mm=[]
    rng=np.random.default_rng(24)
    for i,l in enumerate(classes):
        idx=np.flatnonzero((y==l)&(meta[:,5]=='original'))
        if not len(idx):continue
        a=x[idx];center=a.mean(0)
        j=int(np.argmax(a@center));chosen=[j];sim=a@a[j]
        for _ in range(min(72,len(idx))-1):
            j=int(np.argmin(sim));chosen.append(j);sim=np.maximum(sim,a@a[j]);sim[chosen]=np.inf
        sel=idx[chosen];rr.extend(x[sel]);ii.extend([i]*len(sel));mm.extend(meta[sel])
    return np.array(rr,np.float32),np.array(ii,np.int16),np.array(mm)
def evaluate(pro,classes,y,t,m):
    pred=classes[pro.argmax(1)];ss=np.sort(pro,axis=1)
    acc=(ss[:,-1]>=t)&(ss[:,-1]-ss[:,-2]>=m)&(pred!='Other')
    correct=(pred==y)&acc;known=y!='Other';tp=int(correct.sum());n=int(known.sum())
    return {'n':len(y),'top1_correct':int((pred==y).sum()),'top1_accuracy':float(np.mean(pred==y)),
    'known_n':n,'accepted_n':int(acc.sum()),'correct_accepted':tp,'wrong_accepted':int(acc.sum()-tp),'known_recall':tp/max(1,n),'accepted_precision':tp/max(1,int(acc.sum()))}
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--extra',required=True);p.add_argument('--output',default=str(MODELS));a=p.parse_args();out=Path(a.output)
    f=np.load(a.base);g=np.load(a.extra);X=np.concatenate((f['X'],g['X']));M=np.concatenate((f['meta'],g['meta']));Y=M[:,4]
    train=M[:,0]=='train';valid=M[:,0]=='valid';test=M[:,0]=='test'
    x,y=X[train],Y[train];v,yv=X[valid],Y[valid];mv=M[valid];classes=np.unique(y)
    old=np.load(out/'classifier_v4.npz');assert list(old['classes'])==list(classes)
    vp=softmax(v@old['weights'].T+old['bias'])
    # Real photographs from some datasets occur in sequences, not independent devices.
    # Limit their weight to avoid dominating the independently annotated ElectroCom source.
    sw=np.ones(len(x));sw[M[train,1]=='colour']=.70;sw[M[train,5]!='original']*=.75
    bank,bi,bmeta=make_bank(x,y,M[train],classes);refval=proto_scores(v,bank,bi,len(classes))
    best=None;print('fit',x.shape,'valid',len(v),'test',int(test.sum()),flush=True)
    source_groups=[np.isin(mv[:,1],['electro','elec']),mv[:,1]=='colour',mv[:,1]=='smd',np.isin(mv[:,1],['basic','ary','commons'])]
    for C in [3.,12.,35.]:
        clf=LogisticRegression(C=C,max_iter=300,class_weight='balanced',solver='lbfgs')
        clf.fit(x,y,sample_weight=sw);assert list(clf.classes_)==list(classes)
        for oldblend in [0.,.2,.4]:
            w=(1-oldblend)*clf.coef_+oldblend*old['weights'];b=(1-oldblend)*clf.intercept_+oldblend*old['bias']
            pp=softmax(v@w.T+b)
            for beta in [0.,.15,.30,.45]:
                q=(1-beta)*pp+beta*refval;pred=classes[q.argmax(1)]
                # Balanced by dataset domain and by known classes to avoid easy classes dominating.
                domain=[np.mean(pred[s]==yv[s]) for s in source_groups if s.any()]
                macro=np.mean([np.mean(pred[yv==l]==l) for l in np.unique(yv)])
                rank=.50*np.mean(domain)+.25*macro+.25*np.mean(pred==yv)
                if best is None or rank>best[0]:best=(rank,C,oldblend,beta,w,b,q,domain)
        print('C',C,'current best',best[:4],flush=True)
    rank,C,oldblend,beta,w,b,q,domain=best
    # Calibrate with known-recall / accepted precision weighted toward precision.
    bestpolicy=None
    for threshold in [.52,.56,.6,.64,.68,.72,.78]:
        for margin in [.15,.19,.23,.28]:
            st=evaluate(q,classes,yv,threshold,margin)
            # Average F0.7 across domains containing known components, and penalise SMD false positives.
            scores=[]
            for s in source_groups:
                if not s.any():continue
                z=evaluate(q[s],classes,yv[s],threshold,margin)
                if z['known_n']:
                    p,r=z['accepted_precision'],z['known_recall'];scores.append(1.49*p*r/max(1e-9,.49*p+r))
                else:scores.append(1-z['wrong_accepted']/z['n'])
            key=.5*np.mean(scores)+.5*(1.49*st['accepted_precision']*st['known_recall']/max(1e-9,.49*st['accepted_precision']+st['known_recall']))
            if bestpolicy is None or key>bestpolicy[0]:bestpolicy=(key,threshold,margin,st)
    _,t,mg,valstats=bestpolicy
    np.savez_compressed(out/'classifier.npz',classes=classes,weights=w.astype(np.float32),bias=b.astype(np.float32),start=0,end=768,threshold=np.float32(t),margin=np.float32(mg),reference_blend=np.float32(beta))
    np.savez_compressed(out/'visual_reference_bank.npz',vectors=bank,indices=bi,metadata=bmeta)
    xt,yt,mt=X[test],Y[test],M[test]
    pp=softmax(xt@w.T+b);new=(1-beta)*pp+beta*proto_scores(xt,bank,bi,len(classes));oldq=softmax(xt@old['weights'].T+old['bias'])
    report={'version':'V5','backbone':'DINOv2-small (frozen, quantized)','head':'balanced supervised multinomial logistic regression, validation-selected V4/5 linear mix and optional visual-reference blend','C':C,'v4_logit_blend':oldblend,'reference_blend':beta,'reference_count':len(bank),'train_views':len(x),'original_train_items':int((M[train,5]=='original').sum()),'train_original_counts':dict(collections.Counter(y[M[train,5]=='original'].tolist())),'train_views_by_source':dict(collections.Counter(M[train,1].tolist())),'train_original_by_source':dict(collections.Counter(M[train & (M[:,5]=='original'),1].tolist())),'validation':valstats,'threshold':t,'margin':mg,'test':{}}
    group={'All held-out crops':np.ones(len(yt),bool),'ElectroCom held-out annotated crops + empty regions':mt[:,1]=='electro','Electronic Parts held-out':mt[:,1]=='elec','New overhead RGB sequence holdout':mt[:,1]=='colour','New SMD rejection test':mt[:,1]=='smdhold','New curated product and Commons photographs':np.isin(mt[:,1],['ary','basic','commons'])}
    for n,s in group.items():
        if not s.any():continue
        z={'V4':evaluate(oldq[s],classes,yt[s],max(.52,float(old['threshold'])),max(.15,float(old['margin']))),'V5':evaluate(new[s],classes,yt[s],t,mg)}
        report['test'][n]=z;print(n,z,flush=True)
    report['per_class']={l:{'V4':evaluate(oldq[yt==l],classes,yt[yt==l],max(.52,float(old['threshold'])),max(.15,float(old['margin']))),'V5':evaluate(new[yt==l],classes,yt[yt==l],t,mg)} for l in classes if (yt==l).any()}
    (out/'training_report_v5.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(out/'heldout_predictions_v5.npz',metadata=mt,classes=classes,probabilities_v4=oldq.astype(np.float32),probabilities_v5=new.astype(np.float32))
    print('fit saved',flush=True)
if __name__=='__main__':main()
