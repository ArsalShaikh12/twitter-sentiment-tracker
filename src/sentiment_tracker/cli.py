"""
cli.py — argparse entrypoint.

Usage examples
--------------
  python -m sentiment_tracker run-all
  python -m sentiment_tracker train
  python -m sentiment_tracker train --classifier svc --grid-search
  python -m sentiment_tracker train --no-emoticons   # ablation: remove label leak
  python -m sentiment_tracker compare                # side-by-side ablation table
  python -m sentiment_tracker generate-demo
  python -m sentiment_tracker score data/demo_tweets.csv
  python -m sentiment_tracker visualize data/demo_tweets.scored.csv
  python -m sentiment_tracker visualize data/demo_tweets.scored.csv --resample W
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import pipeline


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sentiment-tracker",
        description="Twitter/X Sentiment Tracker — train, score, and visualize tweet sentiment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  sentiment-tracker run-all                          # full demo end-to-end
  sentiment-tracker train                            # train on built-in corpus
  sentiment-tracker train --classifier svc           # use LinearSVC instead
  sentiment-tracker train --grid-search              # tune hyperparameters
  sentiment-tracker generate-demo                    # create synthetic CSV
  sentiment-tracker score data/demo_tweets.csv       # score a CSV
  sentiment-tracker visualize data/demo_tweets.scored.csv
        """,
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")

    sub = parser.add_subparsers(dest="command", required=True)

    # -- train ------------------------------------------------------------
    p_train = sub.add_parser("train", help="Train on corpus or labelled CSV")
    p_train.add_argument(
        "--data",
        metavar="CSV",
        help="Path to a labelled CSV (text + label columns). "
             "Defaults to the built-in NLTK twitter_samples corpus.",
    )
    p_train.add_argument(
        "--classifier",
        choices=["logistic", "nb", "svc"],
        default=None,
        help="Classifier to use (default: logistic)",
    )
    p_train.add_argument(
        "--grid-search",
        action="store_true",
        help="Run GridSearchCV over key hyperparameters before final fit",
    )
    p_train.add_argument(
        "--no-emoticons",
        action="store_true",
        help=(
            "Ablation mode: strip emoticons instead of mapping them to "
            "emo_pos/emo_neg tokens.  Removes the distant-supervision label "
            "leak in twitter_samples and gives a more honest accuracy estimate."
        ),
    )

    # -- compare ----------------------------------------------------------
    p_cmp = sub.add_parser(
        "compare",
        help="Train both variants (with/without emoticons) and print a side-by-side table",
    )
    p_cmp.add_argument(
        "--classifier",
        choices=["logistic", "nb", "svc"],
        default=None,
        help="Classifier to use for both variants (default: logistic)",
    )

    # -- evaluate-ood -----------------------------------------------------
    p_ood = sub.add_parser(
        "evaluate-ood",
        help="Score the hand-labeled OOD probe set and print per-example results",
    )
    p_ood.add_argument(
        "--data",
        metavar="CSV",
        help="Path to OOD CSV (default: data/ood_eval.csv). "
             "Must have 'text' and 'label' columns; 'category' is optional.",
    )

    # -- generate-demo ----------------------------------------------------
    p_demo = sub.add_parser("generate-demo", help="Create synthetic timestamped demo CSV")
    p_demo.add_argument(
        "--output",
        metavar="PATH",
        help="Output CSV path (default: data/demo_tweets.csv)",
    )

    # -- score ------------------------------------------------------------
    p_score = sub.add_parser("score", help="Score a CSV with the trained model")
    p_score.add_argument("input", metavar="CSV", help="Input CSV file")
    p_score.add_argument("--output", metavar="CSV", help="Output CSV path")
    p_score.add_argument("--text-col", help="Override text column name")
    p_score.add_argument("--timestamp-col", help="Override timestamp column name")

    # -- visualize --------------------------------------------------------
    p_viz = sub.add_parser("visualize", help="Build Plotly charts from a scored CSV")
    p_viz.add_argument("input", metavar="CSV", help="Scored CSV file (must have 'sentiment' column)")
    p_viz.add_argument(
        "--resample",
        default="D",
        choices=["D", "W", "ME"],
        help="Time-series resample frequency: D=daily, W=weekly, ME=monthly (default: D)",
    )

    # -- run-all ----------------------------------------------------------
    p_all = sub.add_parser("run-all", help="Full demo: train -> generate-demo -> score -> visualize")
    p_all.add_argument(
        "--classifier",
        choices=["logistic", "nb", "svc"],
        default=None,
    )
    p_all.add_argument("--resample", default="D", choices=["D", "W", "ME"])

    # -- parse ------------------------------------------------------------
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    try:
        if args.command == "train":
            pipeline.run_train(
                data_path=Path(args.data) if args.data else None,
                classifier=args.classifier,
                grid_search=args.grid_search,
                no_emoticons=args.no_emoticons,
            )

        elif args.command == "compare":
            pipeline.run_comparison(classifier=args.classifier)

        elif args.command == "evaluate-ood":
            pipeline.run_evaluate_ood(
                ood_path=Path(args.data) if args.data else None,
            )

        elif args.command == "generate-demo":
            pipeline.run_generate_demo(
                output_path=Path(args.output) if args.output else None,
            )

        elif args.command == "score":
            pipeline.run_score(
                input_path=Path(args.input),
                output_path=Path(args.output) if args.output else None,
                text_col=args.text_col,
                timestamp_col=args.timestamp_col,
            )

        elif args.command == "visualize":
            pipeline.run_visualize(
                scored_path=Path(args.input),
                resample=args.resample,
            )

        elif args.command == "run-all":
            pipeline.run_all(
                classifier=args.classifier,
                resample=args.resample,
            )

    except (FileNotFoundError, ValueError) as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130

    return 0


if __name__ == "__main__":
    sys.exit(main())
