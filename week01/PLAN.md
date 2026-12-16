This adds up to about 10 hours, Mon Dec 14 to Sun Dec 20. Weeknights are kept to 1 to 1.5 hours and the bigger block falls on Saturday.

- **Mon (1h): Setup.** Install PyTorch with CUDA and confirm `torch.cuda.is_available()` sees the 3060. Clone nanoGPT, run its `shakespeare_char` prep script, and do a 5-minute training run as a smoke test. Create the public GitHub repo you'll use all quarter.
- **Tue (1.5h): Let's build GPT, first half.** Code along through the bigram model, the data loader, and the "mathematical trick" for self-attention. Type everything yourself, don't copy.
- **Wed (1.5h): Let's build GPT, second half.** Add multi-head attention, the feed-forward layer, residual connections, LayerNorm and dropout, then get your own model training to the lecture's loss.
- **Thu (1.5h): CS336 lecture 2.** This covers PyTorch tensors and resource accounting: the roughly 6 × parameters × tokens FLOP rule, and memory for weights, gradients, Adam states and activations. Take notes you can turn into Saturday's table.
- **Fri (1h): Upgrade the training loop.** Add AdamW with separate decay and no-decay parameter groups, linear warmup plus cosine LR decay, gradient clipping at 1.0, a periodic validation loss, and logging to CSV.
- **Sat (2.5h): Train and account.** Run the full model on the 3060 and plot the train and validation loss curves. Change one thing, like learning rate or context length, and compare. Then build the deliverable table: parameters per component (embeddings, attention, MLP), FLOPs per token, and predicted memory. Check the memory prediction against `torch.cuda.max_memory_allocated()`.
- **Sun (1h): Write it up.** Put a short README in the repo with the loss curve, the accounting table, and a paragraph on where prediction and measurement disagreed and why. Commit it.

If Karpathy's lecture feels too fast at the backprop level, watch his micrograd video first (about 2.5 hours) and push Thursday's lecture to the weekend. With your numerics background you'll probably be fine skipping it.

