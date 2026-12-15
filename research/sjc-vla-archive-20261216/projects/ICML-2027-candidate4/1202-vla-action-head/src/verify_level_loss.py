"""Check the exact finite-probe identity and the implemented surrogate, including duplicate actions."""
import argparse
import json
from pathlib import Path
import torch
from direct_actor import coordinates
from level_loss import level_objective


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args();torch.manual_seed(270488);checks=[];max_error=0.;min_slack=float('inf')
    for n in (3,8,23):
        for _ in range(32):
            candidates=torch.randn(1,n,8,3);plan=torch.randn(1,8,3,requires_grad=True);q=torch.rand(1,n);q=(q*10).round()/10
            loss,regret=level_objective(plan,candidates,q,'levels',.25);d=.5*(coordinates(plan)[:,None]-coordinates(candidates)).square().sum(-1);order=torch.sort(q[0]).values.unique();total=0.
            for low,high in zip(order[:-1],order[1:]):
                # Assign all exactly tied boundary outputs using the selected nearest index.
                selected=q[0,d[0].argmin()];total+=float(high-low)*float(selected<high)
            err=abs(total-float(regret));max_error=max(max_error,err);min_slack=min(min_slack,float(loss)-float(regret))
            if err>1e-6 or float(loss)+1e-6<float(regret):raise AssertionError('Finite decision identity or upper bound failed')
            dup=level_objective(plan,torch.cat((candidates,candidates[:,0:1]),1),torch.cat((q,q[:,0:1]),1),'levels',.25)[0]
            if not torch.allclose(dup,loss,atol=3e-5,rtol=3e-5):raise AssertionError('An exact duplicate changed the hard-min level loss')
            if not torch.isfinite(torch.autograd.grad(loss,plan)[0]).all():raise AssertionError('Nonfinite derivative')
            checks.append(n)
    args.out.write_text(json.dumps(dict(cases=len(checks),menu_sizes=sorted(set(checks)),max_layer_cake_error=max_error,min_surrogate_minus_regret=min_slack,duplicate_invariance=True,gradients_finite=True),indent=2)+'\n')

if __name__=='__main__':main()
