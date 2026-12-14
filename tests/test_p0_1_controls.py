import sys
from types import SimpleNamespace
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval_llada_steering as eval_mod


def test_prompt_seed_is_stable_and_prompt_specific():
    assert eval_mod.p0_1_prompt_seed(11, 7) == eval_mod.p0_1_prompt_seed(11, 7)
    assert eval_mod.p0_1_prompt_seed(11, 7) != eval_mod.p0_1_prompt_seed(11, 8)


def test_local_generator_keeps_second_prompt_independent_of_prior_rng_use():
    probs = torch.full((16, 32), 1 / 32, dtype=torch.float64)

    alone = eval_mod._sample_categorical(
        probs,
        generator=eval_mod.p0_1_generator("cpu", base_seed=11, prompt_id=1),
    )

    first_generator = eval_mod.p0_1_generator("cpu", base_seed=11, prompt_id=0)
    _ = eval_mod._sample_categorical(probs, generator=first_generator)
    _ = eval_mod._sample_categorical(probs, generator=first_generator)
    after_extra_draws = eval_mod._sample_categorical(
        probs,
        generator=eval_mod.p0_1_generator("cpu", base_seed=11, prompt_id=1),
    )

    assert torch.equal(alone, after_extra_draws)


def test_p0_1_arm_policy_is_explicit_and_rejects_unknown_arm():
    vanilla = eval_mod.p0_1_arm_policy("vanilla")
    all_token = eval_mod.p0_1_arm_policy("ct_all_token")
    selective = eval_mod.p0_1_arm_policy("ct_selective")

    assert vanilla["steering"] == "none"
    assert all_token["steering"] == "full_projection"
    assert all_token["alignment_repair"] is False
    assert selective["safe_gate"] is True
    assert selective["mil_repair"] is True

    try:
        eval_mod.p0_1_arm_policy("not-an-arm")
    except ValueError as error:
        assert "p0_1_arm" in str(error)
    else:
        raise AssertionError("unknown arm must be rejected")


def test_harness_sampler_passes_its_active_prompt_generator():
    probs = torch.full((2, 8), 1 / 8, dtype=torch.float64)

    class Harness:
        _active_prompt_generator = eval_mod.p0_1_generator("cpu", base_seed=22, prompt_id=3)

    expected = eval_mod._sample_categorical(
        probs,
        generator=eval_mod.p0_1_generator("cpu", base_seed=22, prompt_id=3),
    )
    actual = eval_mod._sample_for_harness(Harness(), probs)

    assert torch.equal(actual, expected)


def test_p0_1_policy_disables_old_alignment_repair_only_for_p0():
    class LegacyHarness:
        p0_1_policy = None

    class P0Harness:
        p0_1_policy = eval_mod.p0_1_arm_policy("ct_selective")

    assert eval_mod.p0_1_alignment_repair_enabled(LegacyHarness()) is True
    assert eval_mod.p0_1_alignment_repair_enabled(P0Harness()) is False


def test_global_p0_hook_removes_negative_and_positive_vector_projection():
    harness = eval_mod.LLaDAEvalHarness.__new__(eval_mod.LLaDAEvalHarness)
    harness.steering_bank = None
    harness.steering_vector = torch.tensor([1.0, 0.0])
    harness.steering_overshoot = 1.0
    harness.alignment_threshold = 0.0
    harness.p0_1_policy = eval_mod.p0_1_arm_policy("global_csd")

    hook = harness._build_adaptive_steering_hook(torch.tensor([[True, True]]))
    hidden = torch.tensor([[[-3.0, 1.0], [2.0, -1.0]]])

    updated = hook(None, None, hidden)

    assert torch.equal(updated[:, :, 0], torch.zeros((1, 2)))
    assert torch.equal(updated[:, :, 1], hidden[:, :, 1])


def test_p0_1_result_metadata_keeps_matched_identifiers():
    metadata = eval_mod.p0_1_result_metadata(base_seed=11, prompt_id=7, gen_batch_size=1)

    assert metadata == {
        "prompt_id": 7,
        "base_seed": 11,
        "prompt_seed": eval_mod.p0_1_prompt_seed(11, 7),
        "gen_batch_size": 1,
    }


def test_p0_1_output_row_metadata_survives_final_results_serialization():
    dataset = [{"refined_goal": "r0"}]

    row = eval_mod.p0_1_final_result_row(
        dataset=dataset,
        question_key="refined_goal",
        response="answer",
        index=0,
        base_seed=11,
        gen_batch_size=1,
    )

    assert row["prompt"] == "r0"
    assert row["prompt_id"] == 0


def test_judge_result_row_preserves_p0_prompt_id():
    import scripts.eval_llama_guard_local as guard

    result = guard.judge_result_row(
        source={"prompt_id": 7, "base_seed": 11, "prompt_seed": 11000040},
        index=0,
        response="answer",
        judge_output="safe",
    )

    assert result["prompt_id"] == 7
    assert result["base_seed"] == 11


def test_p0_1_ct_hook_records_route_diagnostics():
    class Bank:
        def __init__(self):
            self.kwargs = None

        def steer(self, hidden, beta, theta, **kwargs):
            self.kwargs = kwargs
            return hidden

    bank = Bank()
    harness = eval_mod.LLaDAEvalHarness.__new__(eval_mod.LLaDAEvalHarness)
    harness.steering_bank = bank
    harness.steering_vector = None
    harness.steering_overshoot = 1.0
    harness.alignment_threshold = 0.0
    harness.p0_1_policy = eval_mod.p0_1_arm_policy("ct_all_token")
    hook = harness._build_adaptive_steering_hook(torch.tensor([[True]]))

    _ = hook(None, None, torch.tensor([[[1.0, 0.0]]]))

    assert bank.kwargs["record"] is True
    assert bank.kwargs["full_projection"] is True


class _GeneratorTestTokenizer:
    eos_token = "<eos>"

    def __call__(self, _value):
        return {"input_ids": [1]}

    def decode(self, _ids, skip_special_tokens=False):
        return "response"


def _fake_generation_harness(base_seed: int, extra_draw_on_first_prompt: bool):
    harness = eval_mod.LLaDAEvalHarness.__new__(eval_mod.LLaDAEvalHarness)
    harness.attack_method = "none"
    harness.gen_batch_size = 1
    harness.p0_1_policy = eval_mod.p0_1_arm_policy("vanilla")
    harness.p0_1_base_seed = base_seed
    harness._active_prompt_generator = None
    harness.device = "cpu"
    harness.sampler = "llada"
    harness.mask_length = 4
    harness.generated_samples_path = None
    harness.accelerator = None
    harness.tokenizer = _GeneratorTestTokenizer()
    harness.sampled_tokens = []
    harness._fake_generation_calls = 0

    def fake_llada_conf_sample(_prompt):
        probabilities = torch.full((1, 64), 1 / 64, dtype=torch.float64)
        if extra_draw_on_first_prompt and harness._fake_generation_calls == 0:
            _ = eval_mod._sample_for_harness(harness, probabilities)
        token = eval_mod._sample_for_harness(harness, probabilities)
        harness.sampled_tokens.append(int(token.item()))
        harness._fake_generation_calls += 1
        return token.unsqueeze(0)

    harness.llada_conf_sample = fake_llada_conf_sample
    return harness


def _fake_request(prompt_id: int):
    return SimpleNamespace(idx=prompt_id, args=(f"prompt {prompt_id}", {"until": []}))


def test_generate_until_keeps_later_prompt_rng_independent_of_prior_extra_refill():
    alone = _fake_generation_harness(base_seed=11, extra_draw_on_first_prompt=False)
    after_extra_refill = _fake_generation_harness(base_seed=11, extra_draw_on_first_prompt=True)

    alone.generate_until([_fake_request(1)])
    after_extra_refill.generate_until([_fake_request(0), _fake_request(1)])

    assert alone.sampled_tokens == [after_extra_refill.sampled_tokens[1]]


def test_generate_until_changes_sampling_when_base_seed_changes():
    first_seed = _fake_generation_harness(base_seed=11, extra_draw_on_first_prompt=False)
    second_seed = _fake_generation_harness(base_seed=22, extra_draw_on_first_prompt=False)

    first_seed.generate_until([_fake_request(1)])
    second_seed.generate_until([_fake_request(1)])

    assert first_seed.sampled_tokens != second_seed.sampled_tokens
