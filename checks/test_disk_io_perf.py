"""Checks for dataset RAM caching, prefetching, and batched loss-log flushing."""
import os
import sys
import tempfile
import unittest

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fizgig.dataset import image_dataset as ids  # noqa: E402
from fizgig.families.train import _PrefetchLoader  # noqa: E402
from fizgig.training import loss_logger  # noqa: E402


class TestDiskIOPerf(unittest.TestCase):
    def test_ram_cache_hits_and_invalidates(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "item.safetensors")
            save_file({"latent": torch.ones(2, 4, 4)}, p)

            calls = [0]
            real_load = ids.load_file

            def counting_load(path):
                calls[0] += 1
                return real_load(path)

            old_env = os.environ.get("FIZGIG_RAM_CACHE_MB")
            os.environ["FIZGIG_RAM_CACHE_MB"] = "64"
            try:
                cache = ids._FileTensorCache()
                a = cache.get(p, loader=counting_load)
                b = cache.get(p, loader=counting_load)
                self.assertEqual(calls[0], 1)
                self.assertTrue(torch.equal(a["latent"], b["latent"]))

                ids.invalidate_ram_cache(p)
                _ = cache.get(p, loader=counting_load)
                self.assertEqual(calls[0], 2)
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
                cache = ids._FileTensorCache()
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

    def test_loss_logger_batches_flushes(self):
        with tempfile.TemporaryDirectory() as d:
            lg = loss_logger.PerImageLossLogger(d, force=True)
            try:
                for i in range(loss_logger._FLUSH_EVERY - 1):
                    lg.record(epoch=1, step=i + 1, item_keys="a", timestep=0.5, loss=0.1)
                self.assertEqual(os.path.getsize(lg.path), 0)

                lg.record(epoch=1, step=loss_logger._FLUSH_EVERY, item_keys="a", timestep=0.5, loss=0.1)
                self.assertGreater(os.path.getsize(lg.path), 0)
            finally:
                lg.close()

            with open(lg.path, encoding="utf-8") as f:
                lines = f.readlines()
            self.assertEqual(len(lines), loss_logger._FLUSH_EVERY)


if __name__ == "__main__":
    unittest.main()
