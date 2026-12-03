"""Read-only diagnostics on the existing temporal max-pooling and frozen head."""
import torch

def pooling_trace(positioned,head,truth_indices,predicted_indices):
    """No optimizer/parameter gradients; local logit sensitivity is not causality."""
    assert positioned.ndim==3 and positioned.shape[1]==16 and not head.training
    assert all(not p.requires_grad for p in head.parameters())
    baseline,first=positioned.detach().max(dim=1)
    ties=positioned.detach()==baseline[:,None,:]
    counts=ties.sum(dim=1)
    fractions=(ties.to(torch.float64)/counts[:,None,:]).mean(dim=2)
    assert torch.allclose(fractions.sum(1),torch.ones(len(positioned),dtype=torch.float64,device=positioned.device),rtol=0,atol=1e-12)
    with torch.no_grad():reference=head(baseline)
    z=positioned.detach().clone().requires_grad_(True)
    logits=head(z.max(dim=1).values)
    torch.testing.assert_close(logits.detach(),reference,rtol=0,atol=0)
    output=dict(first_winner=first.detach(),tie_counts=counts.detach(),fractional_pool_share=fractions.detach())
    for number,(name,indices) in enumerate([('truth',truth_indices),('predicted',predicted_indices)]):
        selected=logits.gather(1,indices[:,None]).sum()
        gradient=torch.autograd.grad(selected,z,retain_graph=number==0,create_graph=False)[0]
        assert torch.isfinite(gradient).all()
        output[name+'_absolute_logit_gradient_by_frame']=gradient.abs().sum(dim=2).detach()
    assert all(p.grad is None for p in head.parameters())
    return output
