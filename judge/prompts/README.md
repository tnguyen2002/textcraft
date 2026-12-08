# Judge prompts

- `dpo_judge.txt`: the pairwise judge for **DPO pair building only** (`training/dpo_round.py pairs`, `--judge-prompt`).
  Tuned on 91 hand-picked candidate pairs. It holds builds to a high bar and answers `"neither"` when both miss the
  request, so the pair is dropped. On those picks it kept no pair with the winner reversed.

Everything else (including GRPO) uses `SYSTEM` in `judge/run.py`, which is unchanged.
