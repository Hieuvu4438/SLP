"""Properties of the optional ordered path law, independent of A4 weights."""
import torch
import torch.nn.functional as F
from methods.motion_alignment.models.ordered_path import (
    PathField, drive, directed, filter_covariance, filters, lag_moment, path_objective,fit_readout
)
from configs.experiments.motion_alignment.ordered_risk import local_cost


def test_exact_covariance_at_all_lags_and_sign_reversal():
    # Propagate an impulse basis. This checks the analytical Gaussian
    # expectation exactly rather than relying on Monte Carlo tolerance.
    bank=filters(3,5).double()
    basis=torch.eye(3*24,dtype=torch.float64).reshape(-1,3,24)
    h=drive(basis,bank)
    rev=drive(basis,bank.flip(-1))
    for k in (0,1,3,6,11):
        cov=filter_covariance(bank,k)
        torch.testing.assert_close(cov,h[:,0].T@h[:,k])
        torch.testing.assert_close(cov.T,filter_covariance(bank,-k))
        torch.testing.assert_close(cov.T,rev[:,0].T@rev[:,k])
    torch.testing.assert_close(filter_covariance(bank,0),torch.eye(6,dtype=torch.float64),atol=1e-6,rtol=1e-6)
    assert directed(filter_covariance(bank,1)).norm()>0


def test_nonstationary_observation_and_reversal():
    bank=filters(2,4)
    load=torch.randn(1,9,3,4)
    x=drive(torch.eye(34).reshape(34,2,17),bank)
    y=(load@x.unsqueeze(-1)).squeeze(-1)
    for lag in (0,1,3,6):
        expected=lag_moment(load,lag,filter_covariance(bank,lag))
        for i in range(9-lag):
            torch.testing.assert_close(y[:,i].T@y[:,i+lag],expected[0,i])
    # Reversing both the coefficients and filter time direction reverses the path law.
    a=lag_moment(load,1,filter_covariance(bank,1))
    b=lag_moment(load.flip(1),1,filter_covariance(bank,-1))
    torch.testing.assert_close(directed(a),-directed(b.flip(1)))


def test_prediction_padding_and_gradients():
    torch.manual_seed(28)
    net=PathField(text_dim=16,dim=12,width=24,heads=4,drivers=3,radius=5).eval()
    tokens=torch.randn(2,6,16)
    tm=torch.arange(6)[None]<torch.tensor([[4],[6]])
    m=torch.arange(13)[None]<torch.tensor([[7],[13]])
    lang=torch.tensor([0,1])
    mu,load=net(tokens,tm,lang,m)
    a,b=net(tokens[:1,:4],tm[:1,:4],lang[:1],m[:1,:7])
    torch.testing.assert_close(a,mu[:1,:7])
    torch.testing.assert_close(b,load[:1,:7])
    z=net.realize(mu,load,torch.randn(2,3,23))
    assert not z[~m].any()
    targets=torch.randn(2,13,12)
    points=torch.randn(2,13,18)
    readout=fit_readout(targets[m],points[m])
    covs={k:filter_covariance(net.bank,k) for k in [0,1,3,6]}
    loss,diag=path_objective(mu,load,targets,points,m,readout,covs,.6)
    assert torch.isfinite(diag).all()
    check,_=path_objective(mu,load,targets.masked_fill(~m[...,None],42),points.masked_fill(~m[...,None],-1),m,readout,covs,.6)
    torch.testing.assert_close(loss,check)
    loss.backward()
    for layer in (net.mean,net.response[-1]):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.norm()>0


def test_local_objective_masks_and_identity():
    mask=torch.arange(14)[None]<torch.tensor([[12],[14]])
    x=torch.randn(2,14,54,requires_grad=True)
    matched,dyn=local_cost(x,x.detach(),mask)
    assert matched==0 and dyn==0
    y=torch.randn_like(x)
    losses=local_cost(x,y,mask)
    padded=local_cost(F.pad(x,(0,0,0,2)),F.pad(y,(0,0,0,2),value=100),F.pad(mask,(0,2)))
    torch.testing.assert_close(losses,padded)
    sum(losses).backward()
    assert torch.isfinite(x.grad).all() and not x.grad[~mask].any()


def test_lexical_functional_law_matches_impulses_and_closed_form():
    from methods.motion_alignment.models.semantic_path import analysis,score_law,expected_shortfall
    torch.manual_seed(4)
    mask=torch.arange(7)[None]<torch.tensor([[5],[7]])
    a=analysis(mask,3)
    torch.testing.assert_close(a.sum(-1),torch.ones(2,3))
    assert not a[0,:,5:].any()
    bank=filters(3,3)
    mu=torch.randn(2,7,8)
    load=torch.randn(2,7,8,6,requires_grad=True)
    fields=torch.randn(2,5,7,8)
    mean,var=score_law(mu,load,fields,bank,.6)
    basis=torch.eye(39).reshape(39,3,13)
    h=drive(basis,bank)
    sample=.6*torch.einsum('bsde,nse->bnsd',load,h)
    diff=torch.einsum('bnsd,bksd->bnk',sample,fields)
    torch.testing.assert_close(diff.square().sum(1),var)
    normal=expected_shortfall(torch.zeros(1),torch.ones(1),0.)
    torch.testing.assert_close(normal,torch.tensor([.39894228]))
    # Compare exact expected hinge with one-dimensional Gaussian quadrature.
    grid=torch.linspace(-7,7,10001)
    prob=(-.5*grid.square()).softmax(0)
    approx=(F.relu(1-mean[...,None]-var.sqrt()[...,None]*grid)*prob).sum(-1)
    loss=expected_shortfall(mean,var,1.)
    torch.testing.assert_close(loss,approx,atol=3e-5,rtol=3e-5)
    loss.mean().backward()
    assert torch.isfinite(load.grad).all() and load.grad.norm()>0


def test_exact_lexical_gradient_vs_mean_and_duplicates():
    from methods.motion_alignment.models.semantic_path import lexical_loss
    torch.manual_seed(17)
    bank=filters(2,3)
    words=torch.randn(5,3,8)
    m=torch.ones(5,9,dtype=torch.bool)
    mu=torch.zeros(5,9,8,requires_grad=True)
    load=torch.randn(5,9,8,4,requires_grad=True)
    ids=torch.tensor([0,0,0,1,1])
    pos=ids[:,None]==ids[None,:]
    args=(mu,load,m,words,pos,bank,.6)
    exact=lexical_loss(*args,"exact")
    mean=lexical_loss(*args,"mean")
    assert exact>mean
    assert torch.autograd.grad(mean,load,allow_unused=True)[0] is None
    exact.backward()
    assert torch.isfinite(load.grad).all() and load.grad.norm()>0
    assert lexical_loss(mu,load,m,words,torch.ones_like(pos),bank,.6,"exact")==0


def test_conditional_covariance_and_padding():
    from methods.motion_alignment.models.semantic_path import analysis,condition_noise,pullback
    torch.manual_seed(28)
    s,d,r=7,6,3
    n=2*(s+2*r)
    bank=filters(2,r)
    mask=torch.ones(1,s,dtype=torch.bool)
    load=torch.randn(1,s,d,4)
    w=torch.randn(d,3)
    noise=torch.eye(n).reshape(n,2,-1)
    h=condition_noise(load.expand(n,-1,-1,-1),mask.expand(n,-1),bank,noise,(w,),bins=2,slack=.2)
    fields=torch.einsum('bfs,da->bfasd',analysis(mask,2),w).flatten(1,2)
    p=F.normalize(pullback(load,fields,bank).flatten(2),dim=-1)[0].double()
    cov=torch.linalg.inv(torch.eye(n)+p.T@p/.2**2)
    hh=drive(noise,bank).flatten(1).double()
    actual=h.flatten(1).double()
    torch.testing.assert_close(actual.T@actual,hh.T@cov@hh,atol=2e-5,rtol=2e-5)
    padded=condition_noise(F.pad(load,(0,0,0,0,0,2)),F.pad(mask,(0,2)),bank,F.pad(noise[:1],(0,2)),(w,),bins=2)
    torch.testing.assert_close(h[:1],padded[:,:s],atol=1e-5,rtol=1e-5)
