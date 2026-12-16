"""Checks for LoRAStreamOffloader backward overlap, chunked _StagedCopier pipelining, and re-prepare GC skip."""
import copy
import os
import sys
from unittest import mock

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fizgig.krea2 import offloading as koff  # noqa: E402
from fizgig.krea2.offloading import LoRAStreamOffloader, _DirectCopier, _StagedCopier  # noqa: E402
from simgpu import simulated_gpu  # noqa: E402


class _LoRABlock(nn.Module):
    def __init__(self, width=16, rank=2):
        super().__init__()
        self.base1 = nn.Linear(width, width, bias=False)
        self.base2 = nn.Linear(width, width, bias=False)
        self.base1.weight.requires_grad_(False)
        self.base2.weight.requires_grad_(False)
        self.down = nn.Parameter(torch.randn(rank, width) * 0.1)
        self.up = nn.Parameter(torch.randn(width, rank) * 0.1)

    def forward(self, x):
        h = torch.tanh(self.base1(x))
        return x + self.base2(h) + (x @ self.down.t()) @ self.up.t()


def _run_model(blocks, offloader, x):
    for i, blk in enumerate(blocks):
        if offloader is not None:
            offloader.wait_for_block(i)

        def _fn(inp, _b=blk):
            return _b(inp)

        x = checkpoint(_fn, x, use_reentrant=False)
        if offloader is not None:
            offloader.submit_move_blocks_forward(blocks, i)
    return x


def test_backward_wait_defers_until_intervening_resident_blocks_finish():
    """With alternating resident and streamed blocks (N=8, S=4 -> stream_idx=[1, 3, 5, 7]), finishing streamed block 5
    in backward must start prefetching behind immediately, NOT wait for block 3 before resident block 4 runs."""
    torch.manual_seed(0)
    with simulated_gpu():
        blocks = nn.ModuleList(_LoRABlock() for _ in range(8))
        for b in blocks:
            b.down.data = b.down.data.to("cuda")
            b.up.data = b.up.data.to("cuda")
        off = LoRAStreamOffloader("single", list(blocks), 8, 4, True, torch.device("cuda"), ring_size=2,
                                  use_pinned_memory=False)
        assert off.stream_idx == [1, 3, 5, 7]
        off.prepare_block_devices_before_forward(list(blocks))

        events = []
        orig_wait = off.wait_for_block
        orig_load = off._load

        def traced_wait(idx):
            if off._wait_ctx == "bwd":
                events.append(("wait_bwd", idx))
            return orig_wait(idx)

        def traced_load(rank, slot, ctx="fwd"):
            if ctx == "bwd":
                events.append(("load_bwd", off.stream_idx[rank]))
            return orig_load(rank, slot, ctx)

        off.wait_for_block = traced_wait
        off._load = traced_load
        for idx, b in enumerate(blocks):
            b.register_full_backward_pre_hook(lambda _m, _go, i=idx: events.append(("bwd_start", i)))

        x = torch.randn(2, 16, device="cuda", requires_grad=True)
        loss = _run_model(blocks, off, x).pow(2).mean()
        loss.backward()

    # Block 5 finishes -> prefetches block 1; resident block 4 runs BEFORE waiting for streamed block 3.
    i_load1 = events.index(("load_bwd", 1))
    i_bwd4 = events.index(("bwd_start", 4))
    i_wait3 = events.index(("wait_bwd", 3))
    i_bwd3 = events.index(("bwd_start", 3))
    assert i_load1 < i_bwd4 < i_wait3 < i_bwd3, events

    # Same between streamed block 3, resident block 2, and streamed block 1.
    i_bwd2 = events.index(("bwd_start", 2))
    i_wait1 = events.index(("wait_bwd", 1))
    i_bwd1 = events.index(("bwd_start", 1))
    assert i_bwd3 < i_bwd2 < i_wait1 < i_bwd1, events
    # Each streamed block < 7 is waited for once in backward (no duplicate wait on both stream_idx[j] and resident).
    assert [e for e in events if e[0] == "wait_bwd"] == [("wait_bwd", 5), ("wait_bwd", 3), ("wait_bwd", 1)]


@pytest.mark.parametrize("ring_size", [1, 2, 3])
@pytest.mark.parametrize("streamed", [2, 4, 6])
@pytest.mark.parametrize("pinned", [False, True])
def test_stream_offloader_bit_exact_with_multi_chunk_staging(ring_size, streamed, pinned):
    """Across ring sizes, adjacent/interleaved streaming layouts, and multi-chunk _StagedCopier transfers, forward
    outputs and LoRA gradients are bit-for-bit identical (torch.equal) to an unswapped run."""
    torch.manual_seed(42)
    ref_blocks = nn.ModuleList(_LoRABlock(width=32, rank=4) for _ in range(6))
    swap_blocks = copy.deepcopy(ref_blocks)
    xs = [torch.randn(3, 32) for _ in range(3)]

    ref_out = []
    for x in xs:
        y = _run_model(ref_blocks, None, x.clone().requires_grad_(True))
        y.sum().backward()
        grads = [p.grad.detach().clone() for p in ref_blocks.parameters() if p.requires_grad]
        ref_blocks.zero_grad(set_to_none=True)
        ref_out.append((y.detach().clone(), grads))

    with simulated_gpu():
        for b in swap_blocks:
            b.down.data = b.down.data.to("cuda")
            b.up.data = b.up.data.to("cuda")
        off = LoRAStreamOffloader("single", list(swap_blocks), 6, streamed, True, torch.device("cuda"),
                                  ring_size=ring_size, use_pinned_memory=pinned)
        if not pinned:
            # Force ~5 chunks per block (each block holds 2 * 32 * 32 * 4 = 8192 bytes + alignment).
            off.copier.chunk_bytes = 2048
        off.prepare_block_devices_before_forward(list(swap_blocks))

        for step, x in enumerate(xs):
            y = _run_model(swap_blocks, off, x.to("cuda").requires_grad_(True))
            y.sum().backward()
            got_y = y.detach().to("cpu")
            got_grads = [p.grad.detach().to("cpu").clone() for p in swap_blocks.parameters() if p.requires_grad]
            swap_blocks.zero_grad(set_to_none=True)

            want_y, want_grads = ref_out[step]
            assert torch.equal(got_y, want_y), f"forward mismatch at step {step}"
            for gi, (gg, wg) in enumerate(zip(got_grads, want_grads)):
                assert torch.equal(gg, wg), f"grad {gi} mismatch at step {step}"


@pytest.mark.parametrize("nbytes, chunk", [(0, 64), (100, 256), (1024, 256), (1037, 256)])
def test_staged_copier_chunk_boundaries_and_wddm_flush(nbytes, chunk):
    """_StagedCopier copies exact bytes across empty, sub-chunk, exact-multiple, and ragged tail lengths, and queries
    recorded events to flush WDDM's command queue."""
    queried = [0]

    with simulated_gpu():
        orig_query = koff.torch.cuda.Event.query

        def count_query(self):
            queried[0] += 1
            return orig_query(self)

        with mock.patch.object(koff.torch.cuda.Event, "query", count_query):
            copier = _StagedCopier(torch.device("cuda"), num_staging=2, chunk_bytes=chunk)
            src = torch.randint(0, 255, (nbytes,), dtype=torch.uint8, device="cpu")
            dst = torch.zeros(nbytes, dtype=torch.uint8, device="cuda")
            copier.submit("k", dst, src)
            ev = copier.wait("k")
            assert ev is not None
            assert torch.equal(dst.to("cpu"), src)
            expected_chunks = (nbytes + chunk - 1) // chunk if nbytes else 0
            assert queried[0] == expected_chunks + 1  # once per chunk + final completion event

            queried[0] = 0
            direct = _DirectCopier(torch.device("cuda"))
            dst2 = torch.zeros(nbytes, dtype=torch.uint8, device="cuda")
            direct.submit("d", dst2, src)
            assert torch.equal(dst2.to("cpu"), src)
            assert queried[0] == 1


def test_reprepare_skips_gc_and_empty_cache():
    """prepare_block_devices_before_forward cleans memory once on initial setup, not on per-step DOP/prior mode flips."""
    with simulated_gpu():
        blocks = nn.ModuleList(_LoRABlock() for _ in range(4))
        for b in blocks:
            b.down.data = b.down.data.to("cuda")
            b.up.data = b.up.data.to("cuda")
        off = LoRAStreamOffloader("single", list(blocks), 4, 2, True, torch.device("cuda"), use_pinned_memory=False)
        with mock.patch.object(koff, "_clean_memory_on_device") as m_clean:
            off.prepare_block_devices_before_forward(list(blocks))
            assert m_clean.call_count == 1
            off.set_forward_only(True)
            off.prepare_block_devices_before_forward(list(blocks))
            off.set_forward_only(False)
            off.prepare_block_devices_before_forward(list(blocks))
            assert m_clean.call_count == 1
