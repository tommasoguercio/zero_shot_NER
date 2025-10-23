# Zero‑Shot NER with LLMs (Groq): Prompting, Syntactic Tools, and Self‑Consistency

Author: Tommaso Guercio • Master Program: Physics of Data

## Overview
This project explores zero‑shot Named Entity Recognition (NER) using Large Language Models accessed via the Groq API. It systematically evaluates prompting strategies, syntactic information integration, and self‑consistency to extract entities without any supervised training.

The methodology is inspired by the paper: 'Empirical Study of Zero-Shot NER with ChatGPT' by Xie et al. 2023.

Core ideas:
- Treat NER as zero‑shot information extraction from raw text using a fixed label set.
- Improve extraction quality with syntactic reasoning hints (prompting), tool‑augmented syntactic signals (POS/constituency/dependency), and majority‑vote self‑consistency.
- Compare against a supervised spaCy NER baseline.

Notebook: `zero_shot_NER.ipynb`

## Methods at a glance
The notebook implements and compares the following families (single‑shot = all labels in one response; multi‑turn = one label per turn):

- Single‑Shot (Vanilla) JSON extraction
- Decomposed Q&A (Multi‑Turn, per‑label)
- Syntactic Prompting: add a concise reasoning hint
  - Position: front vs back of the instruction
  - Types: POS, Constituency, Dependency
- Tool Augmentation: inject externally parsed syntax (via Stanza)
- Combined: Syntactic Prompting + Tool Augmentation
- Self‑Consistency (two‑stage majority vote)
  1) Mention filtering (>50% of samples)  2) Majority label assignment

The evaluation computes macro per‑type metrics and micro‑averaged precision/recall/F1. A detailed error taxonomy is provided (type errors, boundary errors, spurious/missing), with plots.

## Data
- Dataset: “Name Entity Recognition (NER) Dataset” on Kaggle  
  https://www.kaggle.com/datasets/debasisdotcom/name-entity-recognition-ner-dataset
- Size: ~1M rows with columns: `Sentence #`, `Word`, `POS`, `Tag`
- Labels: BIO with entity codes (e.g., per, org, gpe, geo, tim, eve, art, nat)
- In this notebook, small development/test splits (≈40 sentences each) are used to respect Groq API limits.

Place the CSV at repository root as `NER_dataset.csv` (encoding: latin‑1), or adjust the path in the notebook.

## Dependencies
Python 3.9+ recommended.

Key libraries used:
- groq (Groq API client)
- pandas, numpy
- matplotlib, seaborn
- stanza (POS / constituency / dependency parsing)
- spacy (baseline; uses `en_core_web_lg`)
- scikit‑learn (metrics), jupyter

Model resources:
- Stanza English models: run `stanza.download('en')` once
- spaCy English: `python -m spacy download en_core_web_lg`

## Reproducing the comparisons
- Single‑shot baseline: parse all entities in one JSON response and evaluate.
- Multi‑turn (decomposed Q&A): ask one label at a time in a conversation.
- Syntactic prompting: front/back placement of a short reasoning hint.
- Tool augmentation: inject POS/constituency/dependency strings produced by Stanza.
- Combined (prompting + tool): hybrid of the above.
- Self‑consistency: sample N responses (temperature > 0) and apply the two‑stage vote.

The `TestManager` orchestrates a large grid (≈42 methods), saving partial results to `test_results_checkpoint.json` after each run.

## Key findings (on the sampled splits)
- Single‑shot > Multi‑turn: single‑shot consistently outperforms decomposed Q&A.
- Self‑consistency helps: robust gains via majority voting, reducing hallucinations and type conflicts.
- POS is the most reliable syntactic signal; constituency/dependency can be helpful, but are more variable and token‑expensive.
- On the test split used in this project:  
  Basic single‑shot ≈ 0.39 F1  •  spaCy (en_core_web_lg) ≈ 0.44 F1  •  Best zero‑shot methods up to ≈ 0.59 F1.  
  Notes: absolute values depend on subset size, random sampling, temperature, and rate‑limit constraints.