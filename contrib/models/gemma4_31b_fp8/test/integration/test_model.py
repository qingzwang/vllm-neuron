# SPDX-License-Identifier: Apache-2.0
"""Serves the FP8 checkpoint on one Trainium2 chip and checks its answers. Compiling the graphs takes a few minutes.

    pip install -e contrib/models/gemma4_31b_fp8
    NEURON_LOGICAL_NC_CONFIG=1 pytest contrib/models/gemma4_31b_fp8/test/integration/test_model.py -v -s
"""

import glob
import os

import pytest

MODEL = os.environ.get("GEMMA4_FP8_MODEL_PATH", "RedHatAI/gemma-4-31B-it-FP8-dynamic")

pytestmark = pytest.mark.skipif(not glob.glob("/dev/neuron*"), reason="needs Neuron devices (Trn2)")


@pytest.fixture(scope="module")
def llm():
    from vllm import LLM

    return LLM(
        model=MODEL,
        tensor_parallel_size=8,
        max_model_len=2048,
        max_num_seqs=32,
        max_num_batched_tokens=1024,
        block_size=128,
        gpu_memory_utilization=0.85,
        additional_config={
            "neuron_config": {
                "mixed_prefill_rows": [3],
                "num_seqs_buckets": [32],
                "on_device_sampling_config": {"all_greedy": True},
            }
        },
    )


def _chat(llm, prompts, max_tokens=48):
    from vllm import SamplingParams

    chats = [[{"role": "user", "content": p}] for p in prompts]
    return [o.outputs[0].text.strip() for o in llm.chat(chats, SamplingParams(temperature=0.0, max_tokens=max_tokens))]


def test_answers(llm):
    capital, product = _chat(
        llm, ["What is the capital of France? Answer in one word.", "What is 7 times 8? Answer with the number only."]
    )
    assert "paris" in capital.lower()
    assert "56" in product


def test_prompt_beyond_the_sliding_window(llm):
    """The fact is more than 1024 tokens back, so only the global layers can see it."""
    filler = " ".join(f"item{i}" for i in range(400))
    (answer,) = _chat(llm, [f"The secret word is BANANA.\nHere is a list: {filler}\nWhat is the secret word?"])
    assert "banana" in answer.lower()


def test_prefill_shares_steps_with_decode(llm):
    """More requests than slots, of different lengths: prefill rows and decode tokens of many requests share steps."""
    prompts = [f"{'Read carefully. ' * (i % 7 * 12)}What is {i} plus {i + 1}? Answer with the number only." for i in range(80)]
    answers = _chat(llm, prompts, max_tokens=16)
    correct = sum(str(2 * i + 1) in a for i, a in enumerate(answers))
    assert correct >= 78, answers
