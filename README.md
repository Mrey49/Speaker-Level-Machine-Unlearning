# Speaker-Level Machine Unlearning — Reduced-Scale Replication

An independent reduced-scale implementation and evaluation inspired by [*Towards Privacy-Preserving ASR: Speaker-Level Machine Unlearning*](https://arxiv.org/abs/2610.16196) (Seaone Ok et al.).

The project studies whether speaker information can be removed from a HuBERT-based automatic speech recognition model while retaining transcription performance. It includes implementation of seven unlearning approaches, reproducible training and evaluation scripts, and Kaggle experiment notebooks.

## Methods

Fine-tuning, gradient ascent, random labeling, bad teacher, SCRUB, DUCK, and SAID.

## Data and evaluation

- VCTK 0.92 speech corpus, obtained separately under its licence.
- HuBERT-base encoder with CTC-based ASR training.
- Original model, retain-only (“gold”) comparison, and speaker-level unlearning.
- ASR word error rate (WER), speaker-probe evaluations, and layer-wise representation-based membership inference analysis.

## Running

```bash
pip install -r requirements.txt
VCTK=/path/to/VCTK-Corpus-0.92 EPOCHS=8 SUBSET=100 bash run_all.sh
```

See `notebooks/` for the Kaggle workflows. Hardware, dependencies and dataset paths may need adjustment. The shell script defaults to 25 epochs; 8 is an example reduced-scale run, not a guarantee of exact correspondence to each archived experiment.

## Selected archived observations

In the archived experiment, original and gold unseen-test WER were 8.97% and 11.05%; SAID achieved 8.55% unseen-test WER and 38.16% forget-test WER. A layer-6 forget-set membership-inference accuracy of 94.12% for SAID versus 87.75% for the original model indicates that the results **do not establish successful removal of speaker information**. A saved speaker probe reports 0% forgotten-speaker accuracy with the existing head but 99.02% with a fresh probe, motivating further investigation.

## Limitations

This is a **reduced-scale research replication, not the original paper, an independent publication, a proof of successful unlearning, or a claim of exact numerical reproduction**. Source scripts and archived experimental logs may come from different experimental snapshots. Some logs include failed runs. No full independent GPU reproduction has been verified. Weights and raw speech data are excluded.

## Reference

Seaone Ok, Seungu Han, Eungbeom Kim, and Kyogu Lee, [*Towards Privacy-Preserving ASR: Speaker-Level Machine Unlearning*](https://arxiv.org/abs/2610.16196).
