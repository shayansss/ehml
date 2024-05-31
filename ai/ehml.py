"""Convert FEM data, fit transformations, train models and evaluate EHML."""

import json
import pickle
from contextlib import ExitStack
from pathlib import Path

DATASETS = ("Simple_3D", "knee")
LOSS_LABELS = {
    "dynamic_subgraph": "Dynamic subgraphing",
    "static_subgraph": "Static subgraphing",
    "dynamic_weight": "Dynamic weighting",
    "static_weight": "Static weighting",
    "top_10": "Maximal loss",
    "mse": r"$l_2$ loss",
}


def create_tfrecord(model_dir):
    """Convert each simulation to one record, then remove its array streams."""

    import numpy as np
    import tensorflow as tf
    from tqdm import tqdm

    folder = Path("gnn_datasets") / model_dir
    with (folder / "meta.json").open(encoding="utf-8") as file:
        meta = json.load(file)
    paths = {name: folder / f"{name}.npy" for name in meta["array_names"]}
    with ExitStack() as stack:
        streams = {
            key: stack.enter_context(path.open("rb"))
            for key, path in paths.items()
        }
        with tf.io.TFRecordWriter(str(folder / "data.tfrecord")) as writer:
            for _ in tqdm(range(meta["total_num_samples"]), desc=model_dir):
                features = {}
                for key, stream in streams.items():
                    data = tf.train.BytesList(
                        value=[np.load(stream).tobytes()]
                    )
                    features[key] = tf.train.Feature(bytes_list=data)
                example = tf.train.Example(
                    features=tf.train.Features(feature=features)
                )
                writer.write(example.SerializeToString())
    for path in paths.values():
        path.unlink()


def fit_transformations():
    """Fit statistics on tissue training graphs and generate Figure 6."""

    from ai import learning, reports

    datasets, _ = learning.prepare_graphs(
        model_dir="Simple_3D",
        graph_batch_size={"train": 100, "valid": 1, "test": 1},
        frame_length=2,
        rotation=True,
        interpolation=True,
        max_k=1.0,
        flatten=False,
    )
    train = datasets["train"]
    variants = learning.fit_transformations(train)
    for name, stats in variants.items():
        with open(f"{name}.pkl", "wb") as file:
            pickle.dump(stats, file)
        print(f"Saved {name}.pkl")

    sample = next(iter(train))
    distributions = [sample]
    for stats in variants.values():
        distributions.append(learning.transform(sample, **stats))
    reports.plot_transformations(distributions)


def load_experiment_settings():
    """Read settings by integer experiment ID, keeping original JSON keys."""

    settings = Path(__file__).with_name("experiment.json")
    with settings.open(encoding="utf-8") as file:
        config = json.load(file)
    return {
        int(exp): {name: values[exp] for name, values in config.items()}
        for exp in config["compression_ratio"]
    }


def train(exp_num):
    """Pretrain six DAEs, then train both predictors for each loss."""

    from ai.learning import ModelTools, load_transform_stats

    settings = load_experiment_settings()[exp_num]
    tools = ModelTools(
        model_dir="Simple_3D",
        graph_batch_size={"train": 100, "valid": 1, "test": 5},
        frame_length=settings["frame_length"],
        transformation=load_transform_stats(),
        interpolation=exp_num <= 8,
        rotation=settings["rotation"],
        max_k=settings["maxK"],
    )

    def fit_model(loss_type, model_type):
        print(f"Training experiment {exp_num}: {loss_type}, {model_type}")
        tools.initialize_training(
            compression_ratio=settings["compression_ratio"],
            exp_num=exp_num,
            loss_type=loss_type,
            model_type=model_type,
        )
        tools.fit()
        tools.store_data()

    # Train in reverse display order, starting with ordinary MSE.
    tools.prepare_ds(num_message_passings=0)
    for loss_type in reversed(LOSS_LABELS):
        fit_model(loss_type, "dae")

    tools.prepare_ds(num_message_passings=settings["num_message_passings"])
    # Share one unencoded validation graph across all twelve predictors.
    tools.ds["valid"] = tools.ds["valid"].take(1).cache()
    for loss_type in reversed(LOSS_LABELS):
        tools.load_data(loss_type, exp_num, "dae")
        fit_model(loss_type, "combined")
        fit_model(loss_type, "gnn")


def prepare_evaluation(settings, stats, large_scale):
    """Draw five pooled knee graphs or 100 held-out tissue graphs."""

    from ai.learning import ModelTools

    size = 5 if large_scale else 100
    tools = ModelTools(
        model_dir="knee" if large_scale else "Simple_3D",
        graph_batch_size=dict.fromkeys(("train", "valid", "test"), size),
        frame_length=settings["frame_length"],
        transformation=stats,
        test_all_cases=large_scale,
    )
    tools.prepare_ds(num_message_passings=settings["num_message_passings"])
    return tools, next(iter(tools.ds["test"]))


def compute_error(exp_num, evaluation, *, pointwise=False):
    """Score every checkpoint against the same unmodified test batch."""

    tools, (x, y) = evaluation
    targets = y.numpy()
    mse, pmse = {}, {}
    for model_type in ("gnn", "combined"):
        mse[model_type] = {}
        pmse[model_type] = {}
        for loss in LOSS_LABELS:
            tools.load_data(loss, exp_num, model_type)
            inputs = x
            if model_type == "combined":
                inputs = dict(x, node_features=tools.encoder(x)[None])
            squared = (tools.model(inputs).numpy() - targets) ** 2
            mse[model_type][loss] = squared.mean()
            if pointwise:
                pmse[model_type][loss] = squared.mean(axis=2)[0].tolist()
    return mse, pmse


def evaluate(abaqus_dir):
    """Evaluate paired augmentation conditions and export knee point errors."""

    from ai import reports
    from ai.learning import load_transform_stats

    config = load_experiment_settings()
    stats = load_transform_stats()
    knee, pmse = {}, {}
    for exp_num in range(1, 9):
        settings = config[exp_num]
        ratio = settings["compression_ratio"]
        passes = settings["num_message_passings"]
        key = (
            f"Compression ratio: {ratio} "
            f"and number of message passings: {passes}"
        )
        print(f"Knee: {key}")
        evaluation = prepare_evaluation(settings, stats, large_scale=True)
        knee[ratio, passes] = {}
        pmse[key] = {}
        for label, number in (
            ("With augmentation", exp_num),
            ("Without augmentation", exp_num + 8),
        ):
            scores, errors = compute_error(number, evaluation, pointwise=True)
            knee[ratio, passes][label] = scores
            pmse[key][label] = errors

    abaqus_dir.mkdir(parents=True, exist_ok=True)
    destination = abaqus_dir / "results.pkl"
    with destination.open("wb") as file:
        # Keep Abaqus 2021's Python 2 reader compatible.
        pickle.dump(pmse, file, protocol=2)
    print(f"Saved {destination}")
    reports.knee_results(knee, LOSS_LABELS)

    tissue = {}
    for exp_num in (1, 3, 5, 7, 2, 4, 6, 8):
        print(f"Tissue: experiment {exp_num}")
        settings = config[exp_num]
        evaluation = prepare_evaluation(settings, stats, large_scale=False)
        scores, _ = compute_error(exp_num, evaluation)
        group = tissue.setdefault(settings["num_message_passings"], {})
        group[settings["compression_ratio"]] = scores
    reports.tissue_results(tissue, LOSS_LABELS)
