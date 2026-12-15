# S3 — data parallel with YOUR OWN ring all-reduce.   ring_allreduce(tensor), run(rank, world_size, params)
#
# ring_allreduce(tensor) — replace a 1-D tensor by its sum over all processes, using only send/recv.
#   The processes form a ring: each one sends only to (rank + 1) % N and receives only from (rank - 1) % N.
#   Cut the tensor into N chunks: tensor.tensor_split(N) gives views, so changing a chunk changes the tensor.
#
#   Phase 1, reduce-scatter (N - 1 rounds): send one chunk to the right, receive one from the left,
#            and ADD it to your own copy of that chunk. Afterwards every process has the full sum of one chunk.
#   Phase 2, all-gather (N - 1 rounds): send a finished chunk to the right, receive one from the left
#            and COPY it in. Afterwards everyone has all the finished chunks.
#
#   Draw N = 3 on paper first and work out which chunk index each rank sends in round i.
#
#   Deadlock: if every process first calls a blocking dist.send, they can all wait for each other forever.
#             Use req = dist.isend(...) (does not wait), then dist.recv(...), then req.wait().
#   dist.recv(buffer, src=...) writes into an existing tensor: make it first, e.g. torch.empty_like(chunk).
#
#   Traffic: each process sends 2 * (N - 1) chunks ≈ 2 * (N - 1) / N of the tensor, almost the same for any N.
#   Return the bytes sent, for the bytes_per_step column.
#
#   Test it alone first: in a few processes, compare with dist.all_reduce on random tensors
#   (also with a size that does not divide by N, e.g. 1001).
#
# run(...) — same as builtin_allreduce.py, with ring_allreduce instead of dist.all_reduce.
# Check: same result as single.py.
