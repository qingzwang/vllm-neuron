# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the Qwen3.8 text stack against HF ``Qwen3_5ForCausalLM`` in FP32.

The model is built from the tiny checkpoint of ``qwen38_test_utils``, loaded
with ``load_weights``, bound to a paged KV cache and a recurrent state pool,
and run with step metadata in the Model Runner V2 format. Cases:

* prefill in one step or in two chunks, then decode steps with a pad row;
* prefix caching: a prefill that saves a recurrent checkpoint (two write
  columns), and a second request that resumes from the checkpoint page and
  the shared KV blocks.

Run with:
    VLLM_NEURON_CPU_MODE=1 VLLM_NEURON_BACKEND=neuron_native \\
        pytest contrib/models/qwen3_8_27b/test/unit/test_model_cpu.py -v
"""

import os
from functools import partial

import pytest
import torch

from vllm_neuron import envs

from qwen38_test_utils import (
    TINY_TEXT_OVERRIDES,
    TINY_TP,
    load_text_stack_reference,
    make_tiny_checkpoint,
)

pytestmark = pytest.mark.skipif(not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1.")

COLLECT_TIMEOUT_S = 1800.0
VOCAB_SIZE = TINY_TEXT_OVERRIDES["vocab_size"]
# QWEN38_TEST_BLOCK=1024 runs the K^T cache layout of the attention layers.
BLOCK_SIZE = int(os.environ.get("QWEN38_TEST_BLOCK", "16"))
NUM_BLOCKS = 16
NUM_PAGES = 6
PROMPT_LEN = 37
DECODE_TOKENS = [11, 222, 333, 444]
FP32_REL_TOL = 1e-4
TABLE_WIDTH = 6


def _tokens(seed: int, n: int) -> list[int]:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(3, VOCAB_SIZE, (n,), generator=gen).tolist()


def _prompt() -> list[int]:
    return _tokens(PROMPT_LEN, PROMPT_LEN)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> str:
    return make_tiny_checkpoint(str(tmp_path_factory.mktemp("tiny_qwen38")))


def _layer_names(model):
    attention, recurrent = [], []
    for layer in model.model.layers:
        if hasattr(layer, "self_attn"):
            attention.append(layer.self_attn.layer_name)
        else:
            recurrent.append(layer.linear_attn.layer_name)
    return attention, recurrent


def _metadata(model, *, slot_mapping, block_table, max_query_len, read_pages, write_pages,
              cold, checkpoint_offsets=None, cached_seq_len=None):
    attention, recurrent = _layer_names(model)
    attn_meta = {
        "block_table_tensor": block_table,
        "slot_mapping": slot_mapping,
        "max_query_len": max_query_len,
        "block_size": BLOCK_SIZE,
        "max_blocks_per_seq": block_table.shape[1],
        "decode_token_threshold": 1,
    }
    if cached_seq_len is not None:
        attn_meta["cached_seq_len"] = cached_seq_len
    write = write_pages.to(torch.int32)
    if write.dim() == 1:
        write = write.reshape(-1, 1)
    state_meta = dict(attn_meta)
    state_meta.update(
        {
            "slot_mapping": torch.zeros_like(slot_mapping),
            "recurrent_state_read_page_ids": read_pages.reshape(-1, 1).to(torch.int32),
            "recurrent_state_write_page_ids": write,
            "recurrent_state_cold": cold,
            "recurrent_state_read_valid": (read_pages > 0) & ~cold,
            "recurrent_state_write_valid_mask": write > 0,
        }
    )
    if checkpoint_offsets is not None:
        state_meta["recurrent_state_prefill_checkpoint_offsets"] = checkpoint_offsets.to(torch.int32)
    meta = {name: attn_meta for name in attention}
    meta.update({name: state_meta for name in recurrent})
    return meta


def _slots(blocks: list[int], positions: list[int]) -> list[int]:
    return [blocks[p // BLOCK_SIZE] * BLOCK_SIZE + p % BLOCK_SIZE for p in positions]


def _table(blocks):
    return torch.tensor([blocks + [-1] * (TABLE_WIDTH - len(blocks))], dtype=torch.int32)


def _build_model(checkpoint: str, dtype: torch.dtype):
    from transformers import AutoConfig

    from _local_src import src_module

    config_module = src_module("config")
    model_module = src_module("model")
    hf_config = AutoConfig.from_pretrained(checkpoint)
    config = config_module.Qwen38Config.from_configs(hf_config)
    config.torch_dtype = dtype
    model = model_module.Qwen38ForCausalLM(config)
    model.load_weights(checkpoint, torch.device("cpu"), None)
    return model.eval()


def _bind_caches(model) -> None:
    caches = {}
    for layer in model.model.layers:
        if hasattr(layer, "self_attn"):
            attn = layer.self_attn
            shape = (NUM_BLOCKS, attn.kv_heads_per_rank, BLOCK_SIZE, attn.head_dim)
            caches[attn.layer_name] = [torch.zeros(shape, dtype=attn.dtype), torch.zeros(shape, dtype=attn.dtype)]
        else:
            gdn = layer.linear_attn
            caches[gdn.layer_name] = [
                torch.full((NUM_PAGES, *shape), float("nan"), dtype=dtype)
                for shape, dtype in zip(gdn.state_shapes, gdn.state_dtypes)
            ]
            for view in caches[gdn.layer_name]:
                view[0].zero_()
    model.bind_kv_cache(caches)


def _prefill(model, tokens, start, blocks, read_page, write_pages, cold, offsets=None, padded=128):
    length = len(tokens)
    positions = list(range(start, start + length))
    ids = torch.zeros(padded, dtype=torch.long)
    ids[:length] = torch.tensor(tokens)
    pos = torch.zeros(padded, dtype=torch.long)
    pos[:length] = torch.tensor(positions)
    slots = torch.zeros(padded, dtype=torch.long)
    slots[:length] = torch.tensor(_slots(blocks, positions))
    meta = _metadata(
        model,
        slot_mapping=slots,
        block_table=_table(blocks),
        max_query_len=padded,
        read_pages=torch.tensor([read_page]),
        write_pages=torch.tensor([write_pages]),
        cold=torch.tensor([cold]),
        checkpoint_offsets=None if offsets is None else torch.tensor([offsets]),
    )
    out = model(input_ids=ids, positions=pos, attn_metadata=meta,
                sampling_positions=torch.tensor([length - 1]))
    return out[0]


def _decode(model, token, position, blocks, page):
    ids = torch.tensor([token, 0])
    pos = torch.tensor([position, 0])
    slots = torch.tensor([_slots(blocks, [position])[0], -1])
    table = torch.cat([_table(blocks), torch.full((1, TABLE_WIDTH), -1, dtype=torch.int32)])
    meta = _metadata(
        model,
        slot_mapping=slots,
        block_table=table,
        max_query_len=1,
        read_pages=torch.tensor([page, 0]),
        write_pages=torch.tensor([page, 0]),
        cold=torch.tensor([False, True]),
    )
    out = model(input_ids=ids, positions=pos, attn_metadata=meta, sampling_positions=torch.tensor([0, 1]))
    return out[0]


@torch.no_grad()
def _run_steps(checkpoint: str, chunks: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    model = _build_model(checkpoint, dtype)
    _bind_caches(model)
    prompt = _prompt()
    blocks = [3, 5, 7]
    page = 2
    start = 0
    for index, length in enumerate(chunks):
        out = _prefill(model, prompt[start : start + length], start, blocks, page, [page], index == 0)
        start += length
    logits = [out]
    for step, token in enumerate(DECODE_TOKENS):
        logits.append(_decode(model, token, PROMPT_LEN + step, blocks, page))
    return torch.stack(logits).float()


SHARED = 16  # One shared KV block; the checkpoint is at its end.


@torch.no_grad()
def _run_prefix(checkpoint: str, dtype: torch.dtype) -> torch.Tensor:
    """Request A saves a checkpoint after SHARED tokens; request B resumes from it."""
    model = _build_model(checkpoint, dtype)
    _bind_caches(model)
    prompt_a = _prompt()
    prompt_b = prompt_a[:SHARED] + _tokens(7, PROMPT_LEN - SHARED)
    # A: cold prefill of the whole prompt. Column 0 (page 3) gets the state
    # after SHARED tokens, column 1 (page 2) the final state.
    _prefill(model, prompt_a, 0, [3, 5, 7], 2, [3, 2], True, offsets=SHARED)
    # B: shares block 3 (the first SHARED tokens). It reads checkpoint page 3
    # and writes its final state to page 4.
    out = _prefill(model, prompt_b[SHARED:], SHARED, [3, 8, 9], 3, [4], False)
    logits = [out]
    for step, token in enumerate(DECODE_TOKENS):
        logits.append(_decode(model, token, PROMPT_LEN + step, [3, 8, 9], 4))
    return torch.stack(logits).float(), prompt_b


class _Run(torch.nn.Module):
    def __init__(self, checkpoint: str, chunks, dtype=torch.float32, prefix=False):
        super().__init__()
        self.error = None
        self.logits = None
        try:
            os.environ["NKI_SIMULATOR"] = "0"
            if prefix:
                self.logits = _run_prefix(checkpoint, dtype)[0]
            else:
                self.logits = _run_steps(checkpoint, chunks, dtype)
        except Exception as exc:  # noqa: BLE001
            self.error = exc

    def forward(self):
        if self.error is not None:
            raise self.error
        return self.logits


def _hf_logits(checkpoint: str, tokens: list[int]) -> torch.Tensor:
    model = load_text_stack_reference(checkpoint, torch.float32)
    tokens = tokens + DECODE_TOKENS
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([tokens])).logits[0].float()
    return logits[PROMPT_LEN - 1 : PROMPT_LEN + len(DECODE_TOKENS)]


def _run(checkpoint, chunks, world_size, prefix=False):
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_Run, checkpoint=checkpoint, chunks=chunks, prefix=prefix),
        device="cpu",
    )
    executor.dispatch()
    return executor.collect(timeout=COLLECT_TIMEOUT_S)


def _check(outputs, reference, world_size):
    scale = reference.abs().max().item()
    assert len(outputs) == world_size
    for rank, logits in enumerate(outputs):
        assert logits.shape == reference.shape
        error = (logits - reference).abs().max(dim=-1).values
        print(f"rank {rank}: per-step max error {error.tolist()}, scale {scale:.3f}")
        assert error.max().item() <= FP32_REL_TOL * scale
        assert torch.equal(logits.argmax(-1), reference.argmax(-1))


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", [1, TINY_TP, 4], ids=["tp1", "tp2", "tp4"])
@pytest.mark.parametrize("chunks", [(PROMPT_LEN,), (20, PROMPT_LEN - 20)], ids=["one-step", "two-chunks"])
def test_fp32_logits_match_hf(tiny_checkpoint, world_size, chunks):
    outputs = _run(tiny_checkpoint, chunks, world_size)
    _check(outputs, _hf_logits(tiny_checkpoint, _prompt()), world_size)


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", [1, TINY_TP], ids=["tp1", "tp2"])
def test_prefix_checkpoint_resume_matches_hf(tiny_checkpoint, world_size):
    outputs = _run(tiny_checkpoint, None, world_size, prefix=True)
    prompt_b = _prompt()[:SHARED] + _tokens(7, PROMPT_LEN - SHARED)
    _check(outputs, _hf_logits(tiny_checkpoint, prompt_b), world_size)


ROW = 64  # Row width of the packed prefill test (VLLM_NEURON_PACKED_PREFILL_ROWS).


@torch.no_grad()
def _run_packed(checkpoint: str, dtype: torch.dtype) -> torch.Tensor:
    """Two cold requests in one packed prefill step, one per ROW-token row, then
    one decode step each. Returns [2 requests, 2 steps, vocab]."""
    model = _build_model(checkpoint, dtype)
    _bind_caches(model)
    prompts = [_prompt(), _tokens(9, PROMPT_LEN - 5)]
    blocks = [[3, 5, 7], [8, 9, 10]]
    pages = [2, 4]
    ids = torch.zeros(2 * ROW, dtype=torch.long)
    pos = torch.zeros(2 * ROW, dtype=torch.long)
    slots = torch.zeros(2 * ROW, dtype=torch.long)
    for row, prompt in enumerate(prompts):
        n = len(prompt)
        ids[row * ROW : row * ROW + n] = torch.tensor(prompt)
        pos[row * ROW : row * ROW + n] = torch.arange(n)
        slots[row * ROW : row * ROW + n] = torch.tensor(_slots(blocks[row], list(range(n))))
    meta = _metadata(
        model,
        slot_mapping=slots,
        block_table=torch.cat([_table(b) for b in blocks]),
        max_query_len=2 * ROW,
        read_pages=torch.tensor(pages),
        write_pages=torch.tensor(pages),
        cold=torch.tensor([True, True]),
        cached_seq_len=torch.zeros(2, 1, dtype=torch.int32),
    )
    sample = torch.tensor([len(prompts[0]) - 1, ROW + len(prompts[1]) - 1])
    first = model(input_ids=ids, positions=pos, attn_metadata=meta, sampling_positions=sample)
    second = [
        _decode(model, DECODE_TOKENS[0], len(prompt), blocks[row], pages[row])
        for row, prompt in enumerate(prompts)
    ]
    return torch.stack([torch.stack([first[row], second[row]]) for row in range(2)]).float()


class _PackedRun(torch.nn.Module):
    def __init__(self, checkpoint: str):
        super().__init__()
        self.error = None
        self.logits = None
        try:
            os.environ["NKI_SIMULATOR"] = "0"
            self.logits = _run_packed(checkpoint, torch.float32)
        except Exception as exc:  # noqa: BLE001
            self.error = exc

    def forward(self):
        if self.error is not None:
            raise self.error
        return self.logits


@pytest.mark.usefixtures("dist_cleanup")
@pytest.mark.parametrize("world_size", [1, TINY_TP], ids=["tp1", "tp2"])
def test_packed_prefill_matches_hf(tiny_checkpoint, world_size):
    from vllm_neuron.utils.executor import MPExecutor

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_PackedRun, checkpoint=tiny_checkpoint),
        device="cpu",
    )
    executor.dispatch()
    outputs = executor.collect(timeout=COLLECT_TIMEOUT_S)
    prompts = [_prompt(), _tokens(9, PROMPT_LEN - 5)]
    model = load_text_stack_reference(tiny_checkpoint, torch.float32)
    refs = []
    for prompt in prompts:
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([prompt + DECODE_TOKENS[:1]])).logits[0].float()
        refs.append(logits[len(prompt) - 1 : len(prompt) + 1])
    reference = torch.stack(refs)
    scale = reference.abs().max().item()
    for rank, logits in enumerate(outputs):
        assert logits.shape == reference.shape
        error = (logits - reference).abs().max().item()
        print(f"rank {rank}: max error {error}, scale {scale:.3f}")
        assert error <= FP32_REL_TOL * scale
        assert torch.equal(logits.argmax(-1), reference.argmax(-1))
