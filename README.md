# CityOmni

Official implementation of **CityOmni: A Multimodal Spatiotemporal Foundation Model for Urban Computing**.

## Architecture

![ST-Tokenizer](./images/ST_Tokenizer.png)

![Backbone](./images/backbone.png)

## Repository Structure

- `cityomni/`: model architecture, datasets, training, and evaluation
- `dataset_preprocess/`: preprocessing pipelines for flow, POI, and trajectory data
- `scripts/`: training and evaluation shell scripts

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
bash scripts/run_stage1.sh
bash scripts/run_stage2.sh
bash scripts/run_stage3.sh
bash scripts/run_train_heads.sh
bash scripts/run_eval.sh
```
