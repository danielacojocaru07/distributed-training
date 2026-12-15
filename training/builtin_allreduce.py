# S4 — data parallel with PyTorch's dist.all_reduce.   run(rank, world_size, params)
# Do this one first of the distributed setups: it is the easiest.
#
# Idea: N processes, each with a full copy of the model, each training on its own 1/N of the data.
#       After backward the processes average their gradients, so every copy takes the same step
#       and the copies stay identical.
#
# Start from single.py and add:
#   - init_process(rank, world_size) at the start, destroy_process_group() at the end
#   - the data: shard = rank, num_shards = world_size
#   - between backward() and step():
#       flat gradient -> dist.all_reduce(grads)   (afterwards: the SUM over all processes, in every process)
#       -> divide by world_size -> write back into the model
#   - only rank 0 evaluates, prints and saves (all copies are the same anyway)
#
# Measure: comm_time = time spent in that gradient part.
#          bytes_per_step: you can't see what gloo sends; use the ring formula 2 * (N - 1) / N * (gradient bytes)
#
# Check: the result after 1 epoch must match single.py (same test loss and accuracy), because
#        each step still uses the same 128 samples, split over N workers.
