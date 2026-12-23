"""Signed expert-wise contribution errors for a sealed prediction."""
from .mechanism_metrics import comparison


def signed_comparison(predicted,truth,epsilon=1e-8):
    out=comparison(predicted,truth,epsilon)
    if not out['valid']:return out
    error=predicted-truth
    out.update(mean_signed_error=float(error.mean().item()),
               positive_error_mean=float(error.clamp(min=0).mean().item()),
               negative_error_mean=float(error.clamp(max=0).mean().item()))
    return out


def contributions(weight,gamma,truth_z,pred_m,pred_a,true_m,true_a,*,rms_epsilon,epsilon=1e-8):
    import torch
    if rms_epsilon<=0 or epsilon<=0:raise ValueError('Invalid epsilon')
    w=weight.float();g=gamma.float();z=truth_z.float()
    if w.ndim!=2 or g.shape!=z.shape or w.shape[1]!=z.numel():raise ValueError('Wrong gate geometry')
    if not bool(torch.isfinite(z).all()):raise ValueError('Invalid true state')
    denominator=(z.square().mean()+rms_epsilon).sqrt()
    def project(value):
        if value.shape!=z.shape:raise ValueError('Wrong branch geometry')
        return w@(g*value.float())/denominator
    pm,pa,tm,ta=map(project,(pred_m,pred_a,true_m,true_a))
    return {name:{'raw':signed_comparison(p,t,epsilon),
                  'centered':signed_comparison(p-p.mean(),t-t.mean(),epsilon)}
            for name,p,t in (('m',pm,tm),('a',pa,ta),('sum',pm+pa,tm+ta))}
