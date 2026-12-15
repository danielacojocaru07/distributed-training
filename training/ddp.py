# S5 — PyTorch DistributedDataParallel (DDP), the standard tool.   run(rank, world_size, params)
#
# DDP does what you wrote by hand in S4: during backward() it averages the gradients over all processes.
#
# Start from single.py and add:
#   - init_process / destroy_process_group, data shard = rank of world_size
#   - model = torch.nn.parallel.DistributedDataParallel(model)   before creating the optimizer
#   - the training loop stays exactly as in single.py
#   - only rank 0 evaluates and saves
#
# comm_time: DDP sends gradients while backward is still running, so you cannot time it separately. Report 0.
# bytes_per_step: same formula as S4.
# Check: same result as single.py and S4.
