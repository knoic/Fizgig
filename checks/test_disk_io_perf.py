"""Checks for dataset RAM caching, prefetching, batched loss-log flushing, and the Experimental toggle."""
import os
import sys
import tempfile
import unittest

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.dataset import image_dataset as ids  # noqa: E402
from fizgig.families import form, launch  # noqa: E402
from fizgig.families.registry import get as get_family  # noqa: E402
from fizgig.families.train import _PrefetchLoader  # noqa: E402
from fizgig.training import loss_logger  # noqa: E402


class TestDiskIOPerf(unittest.TestCase):
    def test_ram_cache_off_by_default_and_hits_when_enabled(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "item.safetensors")
            save_file({"latent": torch.ones(2, 4, 4)}, p)

            calls = [0]
            real_load = ids.load_file

            def counting_load(path):
                calls[0] += 1
                return real_load(path)

            old_env = os.environ.pop("FIZGIG_RAM_CACHE_MB", None)
            try:
                # Default (OFF): behaves like before, reads from disk each time
                cache = ids._FileTensorCache()
                cache.get(p, loader=counting_load)
                cache.get(p, loader=counting_load)
                self.assertEqual(calls[0], 2)

                # Enabled (ON): caches in RAM and supports invalidation
                os.environ["FIZGIG_RAM_CACHE_MB"] = "64"
                cache_on = ids._FileTensorCache(enabled=True)
                a = cache_on.get(p, loader=counting_load)
                b = cache_on.get(p, loader=counting_load)
                self.assertEqual(calls[0], 3)
                self.assertTrue(torch.equal(a["latent"], b["latent"]))

                ids.invalidate_ram_cache(p)
                _ = cache_on.get(p, loader=counting_load)
                self.assertEqual(calls[0], 4)
            finally:
                if old_env is None:
                    os.environ.pop("FIZGIG_RAM_CACHE_MB", None)
                else:
                    os.environ["FIZGIG_RAM_CACHE_MB"] = old_env

    def test_ram_cache_disabled_with_zero_mb(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "item.safetensors")
            save_file({"latent": torch.ones(2, 4, 4)}, p)
            calls = [0]
            real_load = ids.load_file

            def counting_load(path):
                calls[0] += 1
                return real_load(path)

            old_env = os.environ.get("FIZGIG_RAM_CACHE_MB")
            os.environ["FIZGIG_RAM_CACHE_MB"] = "0"
            try:
                cache = ids._FileTensorCache(enabled=True)
                cache.get(p, loader=counting_load)
                cache.get(p, loader=counting_load)
                self.assertEqual(calls[0], 2)
            finally:
                if old_env is None:
                    os.environ.pop("FIZGIG_RAM_CACHE_MB", None)
                else:
                    os.environ["FIZGIG_RAM_CACHE_MB"] = old_env

    def test_prefetch_loader_order_len_and_early_break(self):
        items = [{"v": i} for i in range(10)]
        pf = _PrefetchLoader(items, buffer_size=3)
        self.assertEqual(len(pf), 10)
        self.assertEqual([x["v"] for x in pf], list(range(10)))

        seen = []
        for x in pf:
            seen.append(x["v"])
            if x["v"] == 2:
                break
        self.assertEqual(seen, [0, 1, 2])

    def test_prefetch_loader_propagates_error(self):
        def failing():
            yield 1
            raise RuntimeError("boom")

        pf = _PrefetchLoader(failing(), buffer_size=2)
        it = iter(pf)
        self.assertEqual(next(it), 1)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            next(it)

    def test_loss_logger_default_flushes_every_step_and_batches_when_configured(self):
        with tempfile.TemporaryDirectory() as d:
            # Default (flush_every=1): flushes every step, same as before
            lg_default = loss_logger.PerImageLossLogger(d, force=True)
            try:
                lg_default.record(epoch=1, step=1, item_keys="a", timestep=0.5, loss=0.1)
                self.assertGreater(os.path.getsize(lg_default.path), 0)
            finally:
                lg_default.close()

        with tempfile.TemporaryDirectory() as d:
            # Batched (flush_every=20): buffers until 20 records
            lg = loss_logger.PerImageLossLogger(d, force=True, flush_every=20)
            try:
                for i in range(19):
                    lg.record(epoch=1, step=i + 1, item_keys="a", timestep=0.5, loss=0.1)
                self.assertEqual(os.path.getsize(lg.path), 0)

                lg.record(epoch=1, step=20, item_keys="a", timestep=0.5, loss=0.1)
                self.assertGreater(os.path.getsize(lg.path), 0)
            finally:
                lg.close()

            with open(lg.path, encoding="utf-8") as f:
                lines = f.readlines()
            self.assertEqual(len(lines), 20)

    def test_experimental_form_toggle_and_launch_flag(self):
        self.assertFalse(form.DEFAULTS["FAST_DISK_IO"])
        desc = get_family("klein")
        f = form.form(desc)
        exp = [s for s in f["sections"] if s["id"] == "experimental"]
        self.assertEqual(len(exp), 1)
        self.assertEqual(exp[0]["title"], "Experimental")
        self.assertTrue(exp[0]["collapsed"])
        self.assertEqual(
            [r["key"] for r in exp[0]["rows"]],
            ["NATIVE_GQA", "FUSE_BLOCK_PROJECTIONS", "UNCHECKPOINT_BLOCKS", "SWAP_RING_SIZE", "FAST_DISK_IO"],
        )

        base_inputs = {
            **form.DEFAULTS,
            "LORA_OUTPUT_DIR": "out",
            "LORA_OUTPUT_NAME": "test",
        }
        st_off = form.inputs(
            desc, base_inputs,
            models={"dit": "d.safetensors", "vae": "v.safetensors", "text_encoder": "t.safetensors"},
            python="python", repo_dir=".", image_folder="data", cache_root="cache",
            samples_dir="samples",
        )
        import types
        plan = types.SimpleNamespace(
            precision="bf16", blocks_to_swap=0, dirs=[], files=[],
            compiled=False, checkpoints=False, preview_checkpoint_cache=False, preview_int8=False,
        )
        self.assertFalse(st_off["fast_disk_io"])
        st_off["DATASET_CONFIG"] = "ds.toml"
        cmd_off = launch.train_command(desc, st_off, plan)
        self.assertNotIn("--fast_disk_io", cmd_off)

        st_on = form.inputs(
            desc, {**base_inputs, "FAST_DISK_IO": True},
            models={"dit": "d.safetensors", "vae": "v.safetensors", "text_encoder": "t.safetensors"},
            python="python", repo_dir=".", image_folder="data", cache_root="cache",
            samples_dir="samples",
        )
        self.assertTrue(st_on["fast_disk_io"])
        st_on["DATASET_CONFIG"] = "ds.toml"
        cmd_on = launch.train_command(desc, st_on, plan)
        self.assertIn("--fast_disk_io", cmd_on)


if __name__ == "__main__":
    unittest.main()
