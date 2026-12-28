<div align="center">

<img src="assets/banner.png" alt="sba-Fr — Ngambay–French neural machine translation" width="100%"/>

<br/>

**The first Ngambay–French parallel corpus and neural machine-translation baselines.**

[![Paper](https://img.shields.io/badge/arXiv-2308.13497-b31b1b.svg)](https://arxiv.org/abs/2308.13497)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![Masakhane](https://img.shields.io/badge/Masakhane-African_NLP-F7A41D.svg)](https://www.masakhane.io/)

*Sakayo Toadoum Sari, Angela Fan, Lema Logamou Seknewna — RANLP 2023 (NLP4TIA workshop)*

</div>

## Overview

Ngambay (ISO code **sba**) is a Central-African language spoken by more than three
million people, mostly in Chad. Before this work it had **no** machine-translation
resources. This project builds the first Ngambay–French parallel corpus and
fine-tunes pretrained multilingual models to translate between the two languages.

It is part of the [Masakhane](https://www.masakhane.io/) initiative for African-language NLP.

Read the paper for the full method and BLEU results: [arXiv:2308.13497](https://arxiv.org/abs/2308.13497).

## The sba-Fr corpus

About **33,000** aligned Ngambay–French sentence pairs, collected by web-scraping
and parsing open sources, then cleaned and tokenized with care for the diacritics
and special characters of the Ngambay alphabet.

| Split | Pairs |
|-------|------:|
| Train | 21,166 |
| Validation | 6,615 |
| Test | 5,292 |

The data lives in [`Dataset/`](Dataset/) as JSON (`Dataset/sba_fr_JSON/`) and CSV
(`Dataset/sba_fr_CSV/`). Each JSON line is one pair in Hugging Face translation
format:

```json
{"translation": {"fr": "French sentence", "sw": "Ngambay (sba) sentence"}}
```

> Note: the Ngambay side is stored under the key `sw` for compatibility with the
> training scripts — the text is Ngambay (sba), not Swahili.

Sentence-length distributions:

<div align="center">
<img src="Dataset/sba.png" alt="Ngambay sentence lengths" width="48%"/>
<img src="Dataset/fr.png" alt="French sentence lengths" width="48%"/>
</div>

## Models

The baselines fine-tune pretrained multilingual models with Hugging Face
Transformers:

- **M2M100** (`facebook/m2m100_418M`)
- **T5 / mT5**
- **ByT5** (byte-level, robust to the Ngambay orthography)

Translation quality is measured with **BLEU** (sacreBLEU). See the paper for the
scores.

## Usage

```bash
cd Models
pip install -r requirements.txt
```

Training and evaluation are driven by the scripts in [`Models/`](Models/):

- `main.py` — entry point; sets the model, data files, and training arguments.
- `training.py` — the fine-tuning / evaluation loop (Seq2Seq trainer, BLEU).
- `training_arg.py` — model, data, and training argument definitions.
- `test.py` — run a trained model on the test set.

Point the `train_file` / `validation_file` / `test_file` paths and
`model_name_or_path` in `main.py` at your copy of the dataset and the model you
want, then:

```bash
python main.py
```

## Repository layout

```
.
├── Dataset/
│   ├── sba_fr_JSON/        # train / val / test (+ synthetic) in HF JSON format
│   ├── sba_fr_CSV/         # the same data as CSV, plus intermediate files
│   ├── bible_scrapping.Rmd # data collection (scraping) script
│   └── README.md
├── Models/
│   ├── main.py  training.py  training_arg.py  test.py
│   └── requirements.txt
├── split_text_to_sentence_and_save_as_csv_file.ipynb
├── CITATION.cff
└── LICENSE
```

## Citation

```bibtex
@inproceedings{toadoumsari2023ngambay,
  title     = {Ngambay-French Neural Machine Translation (sba-Fr)},
  author    = {Toadoum Sari, Sakayo and Fan, Angela and Logamou Seknewna, Lema},
  booktitle = {Proceedings of the First Workshop on NLP Tools and Resources for
               Translation and Interpreting Applications (NLP4TIA), RANLP 2023},
  year      = {2023},
  eprint    = {2308.13497},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2308.13497}
}
```

## License

Code and dataset are released under the [MIT License](LICENSE).
