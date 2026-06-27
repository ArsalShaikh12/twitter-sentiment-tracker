# Portfolio Case Study — Twitter Sentiment Tracker

## Problem
Brands and analysts need to understand sentiment trends in social media to respond quickly to reputation issues or product feedback.

## My contribution
- Added portfolio documentation explaining why this repo is a strong NLP case study.
- Highlighted the honest evaluation approach instead of overfitting to emoticon-labelled tweets.
- Documented how to extend the project with real Twitter or Kaggle data.

## Key improvements
- Added `PORTFOLIO_NOTE.md` with portfolio focus and upgrade roadmap.
- Clarified the model evaluation story around label leakage and OOD performance.
- Positioned the repo as a sentiment analytics demo rather than a toy classifier.

## Results
- Honest model macro F1: ~0.77
- OOD generalization accuracy: ~0.64
- VADER baseline comparison: +13.5 pp F1 improvement

## Portfolio story
This repo now tells a stronger story about responsible NLP: identify label-leak risk, fix it, and show how honest modeling still improves on rule-based sentiment analysis.

## Next steps
1. Add a `notebooks/portfolio_demo.ipynb` showing data loading, honest training, and chart generation.
2. Add a second data source for cross-domain validation.
3. Include a short visual summary in the README for portfolio reviewers.
