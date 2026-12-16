# Implementation plan

Order, with the gate that had to pass before moving on. Status lives in PROGRESS.md.

1. Read paper and official source; list ambiguities. Gate: every Table 1 value checked.
2. Attention operator. Gate: equality with scalar loops over Eqs. 4-5, exact receptive field, gradcheck.
3. Pure-PyTorch Mamba2 reference. Gate: equals the official Mamba2 (outputs and gradients).
4. Native AttentiveMamba2 on official kernels. Gate: equals the reference.
5. Optimise attention (SDPA, views, Triton), benchmark. Gate: same parity tests.
6. ASR frontend, bidirectional encoder, CTC. Gate: padding invariance; optimised = reference at Table 1 size.
7. Training pipeline. Gate: overfit 32 utterances, decode them, resume mid-epoch, DDP gradient = single-GPU gradient.
8. Ablations on train-clean-100.
9. **Separate milestone, not started:** LibriSpeech-960 training, conformer baseline, TED-LIUM, AED + LM rescoring.
