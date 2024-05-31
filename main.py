"""Run the EHML data preparation, training and reporting workflow."""

import argparse
from pathlib import Path

from ai import ehml


def main(argv=None):
    """Parse command-line arguments and run the selected EHML task."""

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser(
        "convert",
        help="convert FEM arrays to TFRecords and remove converted .npy files",
    )
    convert.add_argument(
        "dataset",
        nargs="?",
        choices=ehml.DATASETS,
        help="default: both datasets",
    )
    commands.add_parser(
        "transform", help="fit tissue transformations and plot distributions"
    )
    training = commands.add_parser("train", help="train one experiment")
    training.add_argument("experiment", type=int, choices=range(1, 17))
    evaluation = commands.add_parser(
        "evaluate", help="print MSE tables and save the boxplot and PMSE"
    )
    evaluation.add_argument(
        "--abaqus-dir",
        type=Path,
        default=Path(r"C:\Temp\DA"),
        help="write results.pkl here (default: %(default)s)",
    )
    commands.add_parser(
        "validation", help="plot validation curves from checkpoint metadata"
    )
    commands.add_parser("runtimes", help="print HF/LF simulation times")
    args = parser.parse_args(argv)

    try:
        if args.command == "convert":
            datasets = (args.dataset,) if args.dataset else ehml.DATASETS
            for dataset in datasets:
                ehml.create_tfrecord(dataset)
        elif args.command == "transform":
            ehml.fit_transformations()
        elif args.command == "train":
            ehml.train(args.experiment)
        elif args.command == "evaluate":
            ehml.evaluate(args.abaqus_dir)
        elif args.command == "validation":
            from ai import reports

            reports.plot_validation(ehml.LOSS_LABELS)
        elif args.command == "runtimes":
            from ai import reports

            reports.runtimes()
    except FileNotFoundError as error:
        parser.error(f"Missing input: {error.filename}")


if __name__ == "__main__":
    main()
