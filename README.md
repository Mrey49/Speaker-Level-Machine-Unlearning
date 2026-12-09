# Speaker Level Machine Unlearning

This project is a replication of [*Towards Privacy-Preserving ASR: Speaker-Level Machine Unlearning*](https://arxiv.org/abs/2610.16196). I wanted to understand how speaker information can be removed from a speech recognition model without affecting its ability to transcribe speech.

## Implementation

I used HuBERT Base and the VCTK 0.92 dataset. The experiments involve training an original model on both the retain and forget speakers and a gold model on only the retain speakers. The gold model serves as a reference for evaluating unlearning.

The following seven unlearning methods are implemented:

- Fine tuning
- Gradient ascent
- Random labeling
- Bad teacher
- SCRUB
- DUCK
- SAID

I evaluated transcription performance using word error rate (WER) and analysed speaker information across the encoder layers using membership inference attacks.

## Experiments and observations

The experiments were conducted on Kaggle GPUs with a reduced training scale due to computational constraints.

| Model | WER on unseen speakers |
| --- | ---: |
| Original | 8.97% |
| Gold | 11.05% |
| SAID | 8.55% |

Although SAID maintained transcription performance on unseen speakers, the membership inference results indicated that speaker information could still be recovered. At layer 6, the forget set MIA accuracy was 94.12% after applying SAID, compared with 87.75% for the original model.

This highlights the difference between suppressing speaker recognition and actually removing speaker information from the model.

The saved results are available in [experimental_results.csv](results/experimental_results.csv) and [layerwise_mia.csv](results/layerwise_mia.csv). They include WER, membership inference accuracy and speaker probe accuracy. Blank entries indicate that the corresponding metric was not present in the saved results.

The layerwise results also include the archived speaker split and same speaker evaluation variants. These evaluate different protocols and should not be directly combined with the main comparison.

## Running the experiments

Install the dependencies and obtain the VCTK 0.92 dataset.

```bash
pip install -r requirements.txt
VCTK=/path/to/VCTK-Corpus-0.92 bash run_all.sh
```

The default configuration uses 100 utterances per speaker, 8 epochs for reference model training and 4 epochs for unlearning. Set `GPUS=2` if two GPUs are available.

For Kaggle, open the [experiment notebook](notebooks/speaker_unlearning_replication.ipynb), enable GPU acceleration and internet access, and run all cells. The notebook downloads the source code and VCTK 0.92 automatically. If you already have prepared audio, you can attach it instead.

The VCTK corpus is available from the [University of Edinburgh](https://doi.org/10.7488/ds/2645).

## Reference

Seaone Ok, Seungu Han, Eungbeom Kim and Kyogu Lee. [Towards Privacy-Preserving ASR: Speaker-Level Machine Unlearning](https://arxiv.org/abs/2610.16196).
