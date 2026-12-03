# Problem 4 — Temperature, Sampling and Diversity in Generative AI
TEC-323 | Team 7 | Section IV, Question 7

## Run locally
Python 3 with dependencies installed:

```bash
python -m pip install -r requirements.txt
python dataset.py
python benchmark.py
```

The scripts use paths relative to their location. They generate a 360-sentence synthetic technical corpus, train a word-level GRU (24-dimensional embeddings, 48 hidden units, 60 epochs, Adam learning rate 0.01, batch size 32), and evaluate nine decoding settings with three sampling seeds (100 outputs each). Model initialization seed and corpus shuffle seed are 42. Sampling seeds are 42, 43, 44. CPU only; no internet/model download required after dependency installation.

## Dataset
Six subject-verb groups, three compatible objects each, five locations and four time expressions. A fixed random split gives 288 unique training sentences and 72 held-out sentences. Corpus rules are in dataset.py. The model learns from tokens, not from grammar rules during decoding; rules are used for evaluation.

## Results
See summary.csv and generated_text.csv for measured values. The held-out teacher-forced perplexity is about 1.9504. Greedy produces one unique sentence per 100 draws; temperature 2.0 produces 98.67% unique sentences but only 36.67% semantic validity. Top-k=5 at T=1.5 produces 86% unique sentences with 94% semantic validity. At fixed T=1.5, removing the top-k restriction reduces validity to 76%.

## Metrics
Unique = number of distinct strings / number generated; distinct1 and distinct2 are corpus-level unique unigram and bigram ratios; repetition = mean within-sentence repeated bigram fraction; syntax = exact template and EOS validity; semantic = syntax plus compatible subject, verb, object; novel_valid = valid sentences not in training divided by all generations; base_nll = mean unmodified model negative log probability of sampled continuation tokens, including EOS. Test perplexity is computed independently on held-out sentences. Times are local CPU measurements, not network latency.

## Limitations
Single small synthetic corpus and one model training seed; sampling repeated with three seeds only. Template validity is not a general natural-language quality metric. Novel valid generations correspond to held-out corpus combinations, not open-domain creativity. The same prompt is used for all generations, and no human ratings are collected. No external pretrained model or dataset is used.

## References
Cho et al. (2014), Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.
Holtzman et al. (2020), The Curious Case of Neural Text Degeneration.
