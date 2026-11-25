"""Frozen-input decomposition diagnostics, separate from retrieval accuracy."""
from pathlib import Path
import importlib.util
import json
import torch
import torch.nn.functional as F


class SolverDiagnostics:
    def __init__(self, module, limit=128):
        self.module, self.limit, self.n, self.calls = module, limit, 0, 0
        self.sums = {}
        self.input_gap = 0.0
        self.hook = module.register_forward_hook(self.capture, with_kwargs=True)

    def capture(self, module, args, kwargs, output):
        self.calls += 1
        if self.calls % 2 == 0 or self.n >= self.limit:
            return  # Evaluator calls original image followed by its flip.
        count = min(kwargs['rgb_tokens'].shape[0], self.limit-self.n)
        tokens = {name: kwargs[name+'_tokens'][:count] for name in module.MODALITIES}
        texts = {name: kwargs[name+'_text_global'][:count] for name in module.MODALITIES}
        y = torch.stack([module._modal_candidate(i, tokens[name], texts[name])
                         for i,name in enumerate(module.MODALITIES)], dim=1)
        d = module._dictionaries()
        saved_mode = module.code_mode
        try:
            for mode in ('shared', 'independent_same_ridge', 'independent_penalty_matched'):
                module.code_mode = mode
                if mode == 'shared':
                    z = module._solve_shared_code(y,d)
                    slots = torch.einsum('bkp,mpd->bmkd',z,d)
                    code_variance = z.new_zeros(count)
                else:
                    z = module._solve_independent_codes(y,d)
                    slots = torch.einsum('bmkp,mpd->bmkd',z,d)
                    code_variance = ((z-z.mean(1,keepdim=True)).square().sum((1,2,3)) /
                                     z.square().sum((1,2,3)).clamp_min(1e-12))
                values = {'semantic_relative_squared_error': ((y-slots).square().sum((1,2,3)) /
                          y.square().sum((1,2,3)).clamp_min(1e-12)),
                          'independent_code_relative_variance': code_variance}
                descriptors = F.normalize(slots.mean(2),dim=-1)
                values['modal_slot_cosine'] = sum((descriptors[:,i]*descriptors[:,j]).sum(-1)
                                                    for i,j in ((0,1),(0,2),(1,2)))/3
                for i,name in enumerate(module.MODALITIES):
                    x = tokens[name]
                    c,_ = module.decoder_attention(module.token_norm(x),slots[:,i],slots[:,i],need_weights=False)
                    r = x-c
                    norm = x.square().sum((1,2)).clamp_min(1e-12)
                    values[name+'/common_energy_over_input'] = c.square().sum((1,2))/norm
                    values[name+'/residual_energy_over_input'] = r.square().sum((1,2))/norm
                    values[name+'/cross_term_over_input'] = 2*(c*r).sum((1,2))/norm
                    if mode == saved_mode:
                        gap = (c-output.common_reconstruction[name][:count]).abs().max()
                        self.input_gap = max(self.input_gap,float(gap))
                for key,value in values.items():
                    k = mode+'/'+key
                    self.sums[k] = self.sums.get(k,0.) + float(value.sum())
        finally:
            module.code_mode = saved_mode
        self.n += count

    def close(self):
        self.hook.remove()

    def result(self):
        return dict(samples=self.n, sampling='first 128 unflipped test samples, descriptive only',
                    active_solver=self.module.code_mode, recomputation_max_abs_gap=self.input_gap,
                    method='All three solvers consume exactly the same frozen Y and D at each checkpoint; decoder unchanged.',
                    energy_note='C and R are not orthogonal. C^2/X^2 and R^2/X^2 are not complementary fractions; sum plus cross term equals one.',
                    metrics={k:v/max(self.n,1) for k,v in self.sums.items()})


def verify():
    from modeling.coda.jesd import JointlyExplainableSemanticDecomposition as Patched
    original_path = Path('/root/autodl-tmp/JESD_REBUTTAL_20261108/rank2_adaptation_src/modeling/coda/jesd.py')
    spec = importlib.util.spec_from_file_location('modeling.coda._original_reference',original_path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    torch.manual_seed(1111)
    kwargs = dict(dim=32,num_heads=4,num_slots=4,latent_dim=8,adapter_rank=2,ridge=.01)
    a = original.JointlyExplainableSemanticDecomposition(**kwargs).eval()
    b = Patched(**kwargs).eval()
    b.load_state_dict(a.state_dict(),strict=True)
    b.code_mode = 'shared'
    inputs = [torch.randn(2,9,32) for _ in range(3)] + [torch.randn(2,32) for _ in range(3)]
    x,y = a(*inputs),b(*inputs)
    assert torch.equal(x.common_slots,y.common_slots)
    for name in a.MODALITIES:
        assert torch.equal(x.common_reconstruction[name],y.common_reconstruction[name])
        assert torch.equal(x.specific_residual[name],y.specific_residual[name])
    for out in (x,y):
        (out.common_slots.square().mean()+sum(t.square().mean() for t in out.common_reconstruction.values())).backward()
    for (ka,pa),(kb,pb) in zip(a.named_parameters(),b.named_parameters()):
        assert ka == kb
        assert (pa.grad is None) == (pb.grad is None)
        if pa.grad is not None:
            assert torch.equal(pa.grad,pb.grad),ka
    candidates = torch.stack([b._modal_candidate(i,inputs[i],inputs[i+3]) for i in range(3)],dim=1).detach()
    d = b._dictionaries().detach()
    shared = b._solve_shared_code(candidates,d)
    shared_slots = torch.einsum('bkp,mpd->bmkd',shared,d)
    objective_shared = (candidates-shared_slots).square().sum()+b.ridge*shared.square().sum()
    report = dict(shared_outputs_bitwise_equal=True,shared_parameter_gradients_bitwise_equal=True,
                  strict_state_dict=True,independent={})
    for mode in ('independent_same_ridge','independent_penalty_matched'):
        b.code_mode = mode
        z = b._solve_independent_codes(candidates,d)
        recon = torch.einsum('bmkp,mpd->bmkd',z,d)
        lam = b.ridge/3 if mode.endswith('matched') else b.ridge
        rhs = torch.einsum('bmkd,mpd->bmkp',candidates,d)
        stationarity = torch.einsum('bmkp,mpq->bmkq',z,torch.einsum('mpd,mqd->mpq',d,d))+lam*z-rhs
        relative = float(stationarity.norm()/rhs.norm())
        assert relative < 1e-5
        assert not torch.allclose(recon,shared_slots)
        obj = (candidates-recon).square().sum()+lam*z.square().sum()
        if mode.endswith('matched'):
            assert obj <= objective_shared + 1e-4
        report['independent'][mode]=dict(stationarity_relative=relative,objective=float(obj),
                                          shared_objective=float(objective_shared),slots_differ=True)
    output = Path('/root/autodl-tmp/JESD_REBUTTAL_20261108/results/solver_verification.json')
    output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    verify()
