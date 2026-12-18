"""CPU checks of flow_grpo/opd.py: adapter switching leaves requires_grad untouched and routes the forward through the
intended adapter; the transition loss equals the trainer's kl_loss formula and vanishes for identical adapters.
Run from the flux/ directory: PYTHONPATH=. python tests/test_opd_port.py"""
import os
import tempfile

import torch
from peft import LoraConfig, get_peft_model

from flow_grpo.opd import STUDENT_ADAPTER, TEACHER_ADAPTER, load_teacher_adapter, opd_transition_loss, teacher_forward
from flow_grpo.diffusers_patch.sd3_sde_with_logprob import meanflow_post_flow_sde_step_with_logprob


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = torch.nn.Linear(8, 8)
        self.to_v = torch.nn.Linear(8, 8)

    def forward(self, x):
        return self.to_v(torch.tanh(self.to_q(x)))


def build():
    torch.manual_seed(0)
    base = Net()
    cfg = LoraConfig(r=4, lora_alpha=8, init_lora_weights="gaussian", target_modules=["to_q", "to_v"])
    return get_peft_model(base, cfg)


def test_adapter_switching():
    # a "teacher" adapter with non-zero B (so it changes the output), saved then loaded next to the student
    teacher = build()
    for n, p in teacher.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.5)
    with tempfile.TemporaryDirectory() as d:
        teacher.save_pretrained(d)
        student = build()  # fresh student: B = 0, so student output == base output
        n = load_teacher_adapter(student, d)
        assert n > 0
        x = torch.randn(3, 8)
        flags_before = {k: p.requires_grad for k, p in student.named_parameters()}
        assert all(flags_before[k] == (f".{STUDENT_ADAPTER}." in k) for k in flags_before), "only the student adapter trains"
        y_student = student(x)
        with teacher_forward(student):
            y_teacher = student(x)
        y_after = student(x)
        assert torch.allclose(y_student, y_after), "active adapter restored"
        assert not torch.allclose(y_student, y_teacher), "teacher forward used the teacher adapter"
        assert torch.allclose(y_teacher, teacher(x)), "teacher forward equals the saved teacher model"
        assert {k: p.requires_grad for k, p in student.named_parameters()} == flags_before, "requires_grad untouched"
        assert not y_teacher.requires_grad and y_student.requires_grad
    print("PASS test_adapter_switching")


def test_loss_matches_trainer_kl_formula():
    torch.manual_seed(1)
    B, T, C = 4, 6, 5
    x = torch.randn(B, T, C)
    u_s, u_t = torch.randn(B, T, C, requires_grad=True), torch.randn(B, T, C)
    v_s, v_t = torch.randn(B, T, C), torch.randn(B, T, C)
    t, r, h = torch.full((B,), 0.75), torch.full((B,), 0.5), torch.full((B,), 0.25)
    xs = x + 0.0
    _, _, mean_s, std = meanflow_post_flow_sde_step_with_logprob(u_s, v_s, xs, t, r, h, noise_level=0.7, prev_sample=x)
    _, _, mean_t, _ = meanflow_post_flow_sde_step_with_logprob(u_t, v_t, xs, t, r, h, noise_level=0.7, prev_sample=x)
    loss = opd_transition_loss(mean_s, mean_t, std)
    ref = (((mean_s - mean_t) ** 2).mean(dim=(1, 2), keepdim=True) / (2 * std ** 2)).reshape(B)  # trainer's kl_loss
    assert torch.allclose(loss, ref, atol=1e-6)
    assert torch.allclose(opd_transition_loss(mean_s, mean_s, std), torch.zeros(B))
    lu = opd_transition_loss(mean_s, mean_t, std, "unweighted")
    assert torch.allclose(lu, loss * (2 * std.reshape(B) ** 2) * 0.5)
    loss.sum().backward()
    assert u_s.grad is not None and torch.isfinite(u_s.grad).all()
    # the same mean-vs-mean quantity as our ImageNet kernel: eps = h, lambda = a (checked there against this function)
    print("PASS test_loss_matches_trainer_kl_formula")


if __name__ == "__main__":
    test_adapter_switching()
    test_loss_matches_trainer_kl_formula()
