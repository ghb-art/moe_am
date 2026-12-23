"""Per-component signed gate contribution error with the true RMS denominator.

Only an evaluator may call these functions after the prediction is sealed.
The true denominator is an attribution convention, not a predictor input.
"""
from __future__ import annotations


def comparison(predicted,truth,epsilon=1e-8):
    import torch
    if (predicted.shape!=truth.shape or not bool(torch.isfinite(predicted).all())
            or not bool(torch.isfinite(truth).all())):
        return {'valid':False,'reason':'nonfinite_or_shape'}
    diff=predicted-truth
    pn=predicted.norm();tn=truth.norm()
    cosine=None if float(pn)==0. or float(tn)==0. else float((predicted@truth/(pn*tn)).item())
    return {'valid':True,'rmse':float(diff.square().mean().sqrt().item()),
            'relative_l2':float((diff.norm()/(tn+epsilon)).item()),
            'cosine':cosine,'cosine_undefined':cosine is None}


def contributions(weight,gamma,truth_z,pred_m,pred_a,true_m,true_a,*,rms_epsilon,epsilon=1e-8):
    import torch
    if rms_epsilon<=0 or epsilon<=0:raise ValueError('Invalid epsilon')
    w=weight.float();g=gamma.float();z=truth_z.float()
    if w.ndim!=2 or g.shape!=z.shape or w.shape[1]!=z.numel():raise ValueError('Wrong gate geometry')
    if not bool(torch.isfinite(z).all()):raise ValueError('Invalid true state')
    denom=(z.square().mean()+rms_epsilon).sqrt()
    def project(value):
        if value.shape!=z.shape:raise ValueError('Wrong branch geometry')
        return w@(g*value.float())/denom
    pm,pa,tm,ta=map(project,(pred_m,pred_a,true_m,true_a))
    result={}
    for name,p,t in (('m',pm,tm),('a',pa,ta),('sum',pm+pa,tm+ta)):
        result[name]={'raw':comparison(p,t,epsilon),
                      'centered':comparison(p-p.mean(),t-t.mean(),epsilon)}
    return result
