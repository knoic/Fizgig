"""Checks for partial gradient checkpointing under LoRAStreamOffloader and the Experimental dropdown."""
import copy
import os
import sys
import types
import unittest
from unittest import mock

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.families import form, launch  # noqa: E402
from fizgig.families.compile import CheckpointedBlock, find_host_compiler  # noqa: E402
from fizgig.families.lora import LoRALinear  # noqa: E402
from fizgig.families.registry import get as get_family  # noqa: E402
from fizgig.families.train import _resolve_uncheckpoint_blocks  # noqa: E402
from fizgig.krea2.offloading import LoRAStreamOffloader  # noqa: E402


class TestPartialCkptStreamSwap(unittest.TestCase):
    def test_form_and_launch_flags(self):
        self.assertEqual(form.DEFAULTS["UNCHECKPOINT_BLOCKS"], "Off")
        desc = get_family("krea2")
        plan = types.SimpleNamespace(
            precision="bf16", blocks_to_swap=26, dirs=[], files=[],
            compiled=True, checkpoints=False, preview_checkpoint_cache=False, preview_int8=False,
        )
        base = {**form.DEFAULTS, "LORA_OUTPUT_DIR": "out", "LORA_OUTPUT_NAME": "t"}
        models = {"dit": "d.safetensors", "vae": "v.safetensors", "text_encoder": "t.safetensors"}

        st_off = form.inputs(desc, base, models=models, python="py", repo_dir=".", image_folder="d",
                             cache_root="c", samples_dir="s")
        st_off["DATASET_CONFIG"] = "ds.toml"
        self.assertNotIn("--uncheckpoint_blocks", launch.train_command(desc, st_off, plan))

        st_auto = form.inputs(desc, {**base, "UNCHECKPOINT_BLOCKS": "Auto (fit free VRAM)"},
                              models=models, python="py", repo_dir=".", image_folder="d",
                              cache_root="c", samples_dir="s")
        st_auto["DATASET_CONFIG"] = "ds.toml"
        cmd_auto = launch.train_command(desc, st_auto, plan)
        idx = cmd_auto.index("--uncheckpoint_blocks")
        self.assertEqual(cmd_auto[idx + 1], "auto")

        st_4 = form.inputs(desc, {**base, "UNCHECKPOINT_BLOCKS": "4 blocks"},
                           models=models, python="py", repo_dir=".", image_folder="d",
                           cache_root="c", samples_dir="s")
        st_4["DATASET_CONFIG"] = "ds.toml"
        cmd_4 = launch.train_command(desc, st_4, plan)
        idx4 = cmd_4.index("--uncheckpoint_blocks")
        self.assertEqual(cmd_4[idx4 + 1], "4")

    def test_resolve_uncheckpoint_blocks_auto_and_guards(self):
        desc = get_family("krea2")
        drv = desc.load_driver()
        stream_dit = types.SimpleNamespace(offloader=object.__new__(LoRAStreamOffloader))
        classic_dit = types.SimpleNamespace(offloader=object())
        fake_param = nn.Parameter(torch.empty(234_600_000, device="meta"))

        class FakeMuon:
            state = {}

        # Off -> 0
        self.assertEqual(_resolve_uncheckpoint_blocks(
            "off", dit=stream_dit, desc=desc, driver=drv, swapped=True,
            gradient_checkpointing=True, finetune=False, params=[fake_param],
            optimizer=FakeMuon(), mp_step=1.0,
        ), 0)

        # Classic swap -> refused (0)
        self.assertEqual(_resolve_uncheckpoint_blocks(
            "6", dit=classic_dit, desc=desc, driver=drv, swapped=True,
            gradient_checkpointing=True, finetune=False, params=[fake_param],
            optimizer=FakeMuon(), mp_step=1.0,
        ), 0)

        # Auto on 16GB card (~9.52 GB free after EMA, 234.6M Muon params, 1.0 MP) -> 4 blocks
        with mock.patch("fizgig.families.quant.free_vram_gb", return_value=9.52):
            n = _resolve_uncheckpoint_blocks(
                "auto", dit=stream_dit, desc=desc, driver=drv, swapped=True,
                gradient_checkpointing=True, finetune=False, params=[fake_param],
                optimizer=FakeMuon(), mp_step=1.0,
            )
            self.assertEqual(n, 4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for stream-ring overwrite parity check")
    def test_cuda_stream_ring_overwrite_with_uncheckpointed_blocks_parity(self):
        find_host_compiler()
        dev = torch.device("cuda")

        class ToyBlk(nn.Module):
            def __init__(self, d=128):
                super().__init__()
                self.l1 = nn.Linear(d, d * 2, bias=False, dtype=torch.bfloat16)
                self.l2 = nn.Linear(d * 2, d, bias=False, dtype=torch.bfloat16)
                self.l1.weight.requires_grad_(False)
                self.l2.weight.requires_grad_(False)

            def forward(self, x):
                return x + self.l2(torch.nn.functional.silu(self.l1(x)))

        torch.manual_seed(42)
        ref_blocks = nn.ModuleList([ToyBlk() for _ in range(6)]).to(dev)
        for b in ref_blocks:
            for nm in ("l1", "l2"):
                ll = LoRALinear(getattr(b, nm))
                ll.home = dev
                ll.add("lora", 8, 8.0, True)
                nn.init.normal_(ll.adapters["lora"][1].weight, std=0.02)
                setattr(b, nm, ll)

        test_blocks = copy.deepcopy(ref_blocks).cpu()
        for b in test_blocks:
            for m in b.modules():
                if isinstance(m, LoRALinear):
                    m.adapters.to(dev)

        x0 = torch.randn(1, 32, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        h = x0
        for b in ref_blocks:
            h = b(h)
        h.float().pow(2).mean().backward()

        # 6 streaming blocks through ring_size=2 with 5 un-checkpointed blocks (slots overwritten multiple times)
        off = LoRAStreamOffloader("single", list(test_blocks), 6, 6, True, dev, ring_size=2, use_pinned_memory=True)
        off.prepare_block_devices_before_forward(list(test_blocks))
        comp_blocks = nn.ModuleList([
            CheckpointedBlock(torch.compile(b, fullgraph=True), ckpt)
            for b, ckpt in zip(test_blocks, [True, False, False, False, False, False])
        ])

        for _ in range(2):
            x1 = x0.detach().clone().requires_grad_(True)
            for p in test_blocks.parameters():
                if p.grad is not None:
                    p.grad = None
            h1 = x1
            for i, cb in enumerate(comp_blocks):
                off.wait_for_block(i)
                h1 = cb(h1)
                off.submit_move_blocks_forward(list(test_blocks), i)
            h1.float().pow(2).mean().backward()

            max_x_err = (x1.grad - x0.grad).abs().max().item()
            max_w_err = max(
                (p1.grad - p0.grad).abs().max().item()
                for p1, p0 in zip(test_blocks.parameters(), ref_blocks.parameters())
                if p0.requires_grad
            )
            self.assertLess(max_x_err, 5e-4)
            self.assertLess(max_w_err, 5e-4)


if __name__ == "__main__":
    unittest.main()
