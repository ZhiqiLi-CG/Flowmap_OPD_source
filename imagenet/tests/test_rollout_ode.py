"""CPU analytic checks of the ODE acquisition routine without loading model weights."""
import ast
from pathlib import Path
import torch

src = Path(__file__).resolve().parents[1] / 'opd_common.py'
node = next(n for n in ast.parse(src.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'rollout_states_ode')
ns = {'torch': torch, 'NATIVE_NODES': [1., .75, .5, .25, 0.]}
calls = []
def velocity(model, x, t, y, who):
    calls.append(t)
    return torch.full_like(x, 2.)
ns['v_call'] = velocity
exec(compile(ast.Module(body=[node], type_ignores=[]), str(src), 'exec'), ns)
z = torch.ones(2, 1, 2, 2, requires_grad=True)
s, t, out = ns['rollout_states_ode'](None, z, None, substeps=8)
assert len(calls) == 32
assert s.shape == (2, 4, 1, 2, 2)
assert torch.allclose(t, torch.tensor([1., .75, .5, .25]))
assert torch.allclose(s[0, :, 0, 0, 0], torch.tensor([1., .5, 0., -.5]))
assert torch.allclose(out, -torch.ones_like(out))
assert not s.requires_grad and not out.requires_grad
assert torch.equal(z, torch.ones_like(z))
ns['v_call'] = lambda model, x, t, y, who: x
_, _, linear = ns['rollout_states_ode'](None, z, None, substeps=8)
assert torch.allclose(linear, torch.full_like(linear, (1.-1./32.)**32))
print('ODE_ROLLOUT_CHECKS_PASSED')
