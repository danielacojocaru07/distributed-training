# tests/test_correctness.py — "correctness first" (proposal, slide 5). Run: python -m pytest tests
#
# pytest only runs files named test_*.py and functions named test_*.
# Distributed tests: start processes with torch.multiprocessing.spawn inside the test. If a process
# raises (e.g. a failing assert), spawn raises in the test, so the test fails.
#
# 1. Ring == built-in
#    In 2 and 4 processes: random tensor (a different seed per rank), copy it,
#    dist.all_reduce the copy, ring_allreduce the original, assert torch.allclose.
#    Also use a size that N doesn't divide (e.g. 1001).
#
# 2. Every setup == single
#    Train 1 epoch with a small model (e.g. hidden 64): once with single, once with the setup.
#    Read both CSVs and compare test loss and accuracy (pytest.approx, abs=1e-3).
#    Expected to match: ps_sync, allreduce, builtin_allreduce, ddp (N = 2 and 4), ps_async with N = 1.
#
# Imports: the tests need the project root on sys.path.
#   Either a tests/conftest.py with sys.path.insert(...), or the same line at the top of this file,
#   BEFORE importing config / main / training.
