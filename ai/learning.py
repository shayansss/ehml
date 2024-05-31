"""Prepare cartilage graphs and train EHML autoencoders and predictors."""

import json
import math
import pickle
import time
from functools import partial
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from sklearn.preprocessing import PowerTransformer
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Dense, Layer
from tqdm import tqdm

AUTOTUNE = tf.data.AUTOTUNE
NODE_FIELDS = ("node_features", "targets")
TRANSFORM_STATS = "Simple_3D_transform_stats"


@tf.function
def yeo_johnson_transform(x, lambdas):
    positive = tf.where(
        lambdas != 0,
        (tf.pow(x + 1, lambdas) - 1) / lambdas,
        tf.math.log(x + 1),
    )
    negative = tf.where(
        lambdas != 2,
        -(tf.pow(-x + 1, 2 - lambdas) - 1) / (2 - lambdas),
        -tf.math.log(-x + 1),
    )
    return tf.where(x >= 0, positive, negative)


@tf.function
def transform(data, mins, maxs, lambda_dict, cbrt, keys=NODE_FIELDS):
    """Apply Yeo-Johnson, cube root and scaling in that order where enabled."""

    result = {}
    for key in keys:
        values = data[key]
        if lambda_dict[key] is not None:
            values = yeo_johnson_transform(values, lambda_dict[key])
        if cbrt[key] is not None:
            values = tf.experimental.numpy.cbrt(values)
        if mins[key] is not None and maxs[key] is not None:
            low = tf.reshape(mins[key], [1, 1, -1])
            high = tf.reshape(maxs[key], [1, 1, -1])
            values = 2 * ((values - low) / (high - low + 1e-8)) - 1
        result[key] = values
    return result


def _random_frames(data):
    """Draw one time frame independently for each node or edge."""

    indices = tf.random.uniform(
        [data.shape[0]], maxval=data.shape[1], dtype=tf.int32
    )
    return tf.gather(data, indices, batch_dims=1)


def get_lambdas(dataset, num_iterations, alpha=0.9):
    """Estimate Yeo-Johnson parameters with an exponential moving average."""

    lambdas = {}
    for sample in tqdm(dataset.take(num_iterations), desc="Yeo-Johnson"):
        for key in NODE_FIELDS:
            estimator = PowerTransformer(
                method="yeo-johnson", standardize=False
            )
            estimator.fit(_random_frames(sample[key]))
            current = tf.constant(estimator.lambdas_, dtype=tf.float32)
            if key in lambdas:
                current = alpha * lambdas[key] + (1 - alpha) * current
            lambdas[key] = current
    return lambdas


def get_min_max_stats(
    dataset, num_iterations, keys=NODE_FIELDS, lambda_dict=None, cbrt=False
):
    mins, maxs = {}, {}
    for sample in tqdm(dataset.take(num_iterations), desc="Min-max"):
        for key in keys:
            data = _random_frames(sample[key])
            if lambda_dict is not None:
                data = yeo_johnson_transform(data, lambda_dict[key])
            if cbrt:
                data = tf.experimental.numpy.cbrt(data)
            low = tf.reduce_min(data, axis=0)
            high = tf.reduce_max(data, axis=0)
            mins[key] = tf.minimum(mins[key], low) if key in mins else low
            maxs[key] = tf.maximum(maxs[key], high) if key in maxs else high
    return {"mins": mins, "maxs": maxs}


def fit_transformations(dataset, num_iterations=10):
    """Fit four Figure 6 variants on unflattened training graphs."""

    lambdas = get_lambdas(dataset, num_iterations)
    lambdas["edge_features"] = None
    disabled = dict.fromkeys(lambdas)
    cube_root = {"node_features": True, "targets": True, "edge_features": None}
    edges = get_min_max_stats(dataset, num_iterations, keys=("edge_features",))
    normalized = get_min_max_stats(dataset, num_iterations)
    full = get_min_max_stats(
        dataset, num_iterations, lambda_dict=lambdas, cbrt=True
    )
    for key in ("mins", "maxs"):
        normalized[key].update(edges[key])
        full[key].update(edges[key])

    return {
        "with_norm_stats": dict(
            normalized, lambda_dict=disabled, cbrt=disabled
        ),
        "with_yeo_stats": {
            "mins": disabled,
            "maxs": disabled,
            "lambda_dict": lambdas,
            "cbrt": disabled,
        },
        "with_cbrt_stats": {
            "mins": disabled,
            "maxs": disabled,
            "lambda_dict": disabled,
            "cbrt": cube_root,
        },
        TRANSFORM_STATS: dict(full, lambda_dict=lambdas, cbrt=cube_root),
    }


def load_transform_stats(name=TRANSFORM_STATS):
    """Read statistics saved as tensors or NumPy arrays."""

    with open(f"{name}.pkl", "rb") as file:
        stats = pickle.load(file)
    return tf.nest.map_structure(
        lambda x: tf.convert_to_tensor(x) if isinstance(x, np.ndarray) else x,
        stats,
    )


@tf.function
def calc_lin_interp_coeffs(t, inner_t):
    """Find bracketing samples and weights for interior time points."""

    tf.debugging.assert_rank(t, 1)
    tf.debugging.assert_greater(tf.shape(t)[0], 2)
    tf.debugging.assert_rank(inner_t, 1)
    right = tf.searchsorted(t, inner_t, side="right")
    left = right - 1
    start = tf.gather(t, left)
    end = tf.gather(t, right)
    weight = (inner_t - start) / (end - start)
    tf.debugging.assert_greater_equal(weight, 0.0)
    tf.debugging.assert_less_equal(weight, 1.0)
    return 1 - weight, weight, left, right


@tf.function
def lin_nd_sampler(data, k_0, k_1, left, right, frame_length):
    """Interpolate along time and retain left-hand integer labels."""

    values = tf.gather(data, left, axis=1)
    if data.dtype not in (tf.int32, tf.int64):
        shape = [1, frame_length] + [1] * (data.shape.rank - 2)
        values = tf.reshape(k_0, shape) * values + tf.reshape(
            k_1, shape
        ) * tf.gather(data, right, axis=1)
    values.set_shape([data.shape[0], frame_length, *data.shape[2:]])
    return values


@tf.function
def parse(proto, meta):
    """Decode FEM arrays and repeat static fields over a trajectory."""

    features = {
        key: tf.io.VarLenFeature(tf.string) for key in meta["array_names"]
    }
    tensors = tf.io.parse_single_example(proto, features)
    length = tf.io.decode_raw(
        tensors["trajectory_length"].values,
        getattr(tf, meta["arrays"]["trajectory_length"]["dtype"]),
    )
    length = tf.cast(tf.squeeze(length), tf.int32)
    arrays = {}
    for key, field in meta["arrays"].items():
        if key == "trajectory_length":
            continue
        data = tf.io.decode_raw(
            tensors[key].values, getattr(tf, field["dtype"])
        )
        data = tf.reshape(data, field["shape"])
        if data.shape[1] == 1:
            data = tf.tile(data, [1, length, 1])
        arrays[key] = data

    groups = {}
    for key in sorted(meta["dicts"]):
        groups[key] = {i: arrays.pop(f"{key}_{i}") for i in meta["dicts"][key]}
    return {
        "trajectory": arrays,
        "trajectory_dict": groups,
        "trajectory_length": length,
    }


@tf.function
def define_trajectory(sample, num_equally_spaced_frames=10):
    """Resample LF inputs and four HF targets, keeping both endpoints."""

    fields = sample["trajectory"]
    groups = sample["trajectory_dict"]
    trajectory = {
        "node_features": {
            "v": tf.concat(
                [fields["hf_ref_vec_1"], fields["hf_ref_vec_2"]], axis=-1
            ),
            "t": tf.concat(
                [fields["lf_stress"], fields["lf_strain"]], axis=-1
            ),
        },
        "target": {
            "s": tf.concat(
                [
                    fields["hf_pore_pressure"],
                    fields["hf_gag_stress"],
                    fields["hf_fibrilar_stress_mises"],
                    fields["hf_non_fibrilar_stress_mises"],
                ],
                axis=-1,
            )
        },
    }
    topology = {
        "edges": {"s": groups["lf_edges"]},
        "augmented_senders": {"s": groups["lf_augmented_senders"]},
        "augmented_receivers": {"s": groups["lf_augmented_receivers"]},
        "augmented_dx": {"v": groups["lf_augmented_dx"]},
        "augmented_x0": {"v": groups["lf_augmented_x0"]},
    }
    times = tf.reshape(fields["hf_time"], [-1])
    grid = tf.linspace(times[0], times[-1], num_equally_spaced_frames)
    weights = calc_lin_interp_coeffs(times, grid[1:-1])

    def resample(data):
        middle = lin_nd_sampler(data, *weights, num_equally_spaced_frames - 2)
        return tf.concat([data[:, :1], middle, data[:, -1:]], axis=1)

    return {
        "trajectory": tf.nest.map_structure(resample, trajectory),
        "trajectory_dict": tf.nest.map_structure(resample, topology),
        "trajectory_length": num_equally_spaced_frames,
        "node_type": tf.cast(
            fields["lf_node_type"][:, 0, tf.newaxis], tf.float32
        ),
        "time": grid,
    }


@tf.function
def rotate_3d_symmetric_tensor(tensor, rotation):
    """Rotate symmetric tensors in Abaqus component order."""

    shape = tensor.shape
    tensor = tf.reshape(tensor, [*shape[:-1], shape[-1] // 6, 6])
    tensor = tf.stack(
        [
            tf.stack(
                [tensor[..., 0], tensor[..., 3], tensor[..., 4]], axis=-1
            ),
            tf.stack(
                [tensor[..., 3], tensor[..., 1], tensor[..., 5]], axis=-1
            ),
            tf.stack(
                [tensor[..., 4], tensor[..., 5], tensor[..., 2]], axis=-1
            ),
        ],
        axis=-1,
    )
    tensor = tf.matmul(tf.transpose(rotation), tf.matmul(tensor, rotation))
    components = tf.stack(
        [
            tensor[..., 0, 0],
            tensor[..., 1, 1],
            tensor[..., 2, 2],
            tensor[..., 0, 1],
            tensor[..., 0, 2],
            tensor[..., 1, 2],
        ],
        axis=-1,
    )
    return tf.reshape(components, shape)


@tf.function
def rotate_3d_vector(vector, rotation):
    shape = vector.shape
    vectors = tf.reshape(vector, [*shape[:-1], shape[-1] // 3, 3])
    return tf.reshape(tf.matmul(vectors, rotation), shape)


@tf.function
def generate_random_3d_rotation():
    """Construct a ZYX rotation from three independently sampled angles."""

    roll = tf.random.uniform([], 0, 2 * math.pi)
    pitch = tf.random.uniform([], 0, 2 * math.pi)
    yaw = tf.random.uniform([], 0, 2 * math.pi)
    cos_roll, sin_roll = tf.cos(roll), tf.sin(roll)
    cos_pitch, sin_pitch = tf.cos(pitch), tf.sin(pitch)
    cos_yaw, sin_yaw = tf.cos(yaw), tf.sin(yaw)
    return tf.stack(
        [
            [
                cos_yaw * cos_pitch,
                cos_yaw * sin_pitch * sin_roll - sin_yaw * cos_roll,
                cos_yaw * sin_pitch * cos_roll + sin_yaw * sin_roll,
            ],
            [
                sin_yaw * cos_pitch,
                sin_yaw * sin_pitch * sin_roll + cos_yaw * cos_roll,
                sin_yaw * sin_pitch * cos_roll - cos_yaw * sin_roll,
            ],
            [-sin_pitch, cos_pitch * sin_roll, cos_pitch * cos_roll],
        ]
    )


@tf.function
def generate_frames(
    sample, frame_length, rotation=False, interpolation=False, min_start=0
):
    """Sample one window, with a common rotation for all spatial fields."""

    times = sample["time"]
    if interpolation:
        dt = tf.random.uniform(
            [], minval=times[-1] / 1000, maxval=times[-1] / 10
        )
        start = tf.random.uniform(
            [], minval=1e-7, maxval=times[-1] - dt - 1e-7
        )
        window = tf.sort(start + tf.random.uniform([frame_length], maxval=dt))
        weights = calc_lin_interp_coeffs(times, window)

        def select(data):
            return lin_nd_sampler(data, *weights, frame_length)

    else:
        start = tf.random.uniform(
            [],
            minval=min_start,
            maxval=sample["trajectory_length"] - frame_length + 1,
            dtype=tf.int32,
        )
        window = times[start : start + frame_length]

        def select(data):
            selected = data[:, start : start + frame_length]
            selected.set_shape([data.shape[0], frame_length, *data.shape[2:]])
            return selected

    fields = sample["trajectory"]["node_features"]
    vectors = select(fields["v"])
    tensors = select(fields["t"])
    if rotation:
        matrix = generate_random_3d_rotation()
        vectors = rotate_3d_vector(vectors, matrix)
        # Convert only LE12, LE13 and LE23 from engineering shear and back.
        scale = tf.constant([1.0] * 9 + [0.5] * 3, dtype=tensors.dtype)
        tensors = rotate_3d_symmetric_tensor(tensors * scale, matrix) / scale

    topology = {}
    for key, group in sample["trajectory_dict"].items():
        values = {}
        components = group["v"] if "v" in group else group["s"]
        for degree, data in components.items():
            values[degree] = select(data)
            if rotation and "v" in group:
                values[degree] = rotate_3d_vector(values[degree], matrix)
        topology[key] = values

    relative_time = tf.tile(
        tf.reshape(window - window[-1], [1, frame_length, 1]),
        [vectors.shape[0], 1, 1],
    )
    features = tf.concat([vectors, tensors, relative_time], axis=-1)
    targets = select(sample["trajectory"]["target"]["s"])
    return {
        "trajectory": {"node_features": features, "target": targets[:, -1:]},
        "trajectory_dict": topology,
        "node_type": tf.tile(sample["node_type"], [1, frame_length, 1]),
    }


@tf.function
def graph_sum(sample, batch_size):
    """Combine disjoint graphs by offsetting only node indices."""

    topology = sample["trajectory_dict"]
    edges = tf.concat(list(topology["edges"].values()), axis=1)
    offsets = (tf.reduce_max(edges) + 1) * tf.range(batch_size)
    offsets = offsets[:, tf.newaxis, tf.newaxis, tf.newaxis]

    def merge(data):
        return tf.reshape(data, [-1, *data.shape[2:]])

    groups = {}
    for key, values in topology.items():
        if key in ("edges", "augmented_senders", "augmented_receivers"):
            groups[key] = {i: merge(v + offsets) for i, v in values.items()}
        else:
            groups[key] = {i: merge(v) for i, v in values.items()}
    return {
        "trajectory_dict": groups,
        "trajectory": {k: merge(v) for k, v in sample["trajectory"].items()},
        "node_type": merge(sample["node_type"]),
    }


@tf.function
def define_edges(positions, senders, receivers):
    relative = tf.gather(positions, senders) - tf.gather(positions, receivers)
    length = tf.norm(relative, axis=-1, keepdims=True)
    return tf.concat([relative, length], axis=-1)


@tf.function
def make_graph(sample, max_k=1.0, transformation=None, flatten=True):
    """Move nodes along allowable edges and interpolate their features."""

    trajectory = sample["trajectory"]
    topology = sample["trajectory_dict"]
    groups = topology["augmented_senders"]
    sources = {key: group[:, 0, 0] for key, group in groups.items()}
    original = {key: topology["augmented_x0"][key][:, :, 0] for key in groups}
    # Restore node order before looking up any receiver coordinates.
    order = tf.argsort(tf.concat(list(sources.values()), axis=0))
    positions = tf.gather(tf.concat(list(original.values()), axis=0), order)
    moved = []
    interpolated = {key: [] for key in trajectory}
    for degree, sender in sources.items():
        x0 = original[degree]
        if degree == 0:
            moved.append(x0)
            for key, data in trajectory.items():
                interpolated[key].append(tf.gather(data, sender))
            continue

        dx = topology["augmented_dx"][degree]
        index = tf.random.uniform(dx.shape[:1], maxval=degree, dtype=tf.int32)
        offset = tf.gather(dx, index, axis=2, batch_dims=1)
        k = tf.random.uniform(dx.shape[:1], maxval=max_k)
        new_pos = x0 + k[:, tf.newaxis, tf.newaxis] * offset
        moved.append(new_pos)
        receiver = tf.gather(
            topology["augmented_receivers"][degree],
            index,
            axis=2,
            batch_dims=1,
        )[:, 0]
        # Use actual travel distance: some allowable paths span half an edge.
        delta = tf.gather(positions, receiver) - x0
        fraction = tf.math.divide_no_nan(
            tf.norm(new_pos - x0, axis=[1, 2], keepdims=True),
            tf.norm(delta, axis=[1, 2], keepdims=True),
        )
        for key, data in trajectory.items():
            interpolated[key].append(
                (1 - fraction) * tf.gather(data, sender)
                + fraction * tf.gather(data, receiver)
            )

    updated = tf.gather(tf.concat(moved, axis=0), order)
    fields = {
        key: tf.gather(tf.concat(values, axis=0), order)
        for key, values in interpolated.items()
    }
    edges = topology["edges"]
    pairs = tf.concat([edges[k][:, 0] for k in sorted(edges)], axis=0)
    pairs = tf.gather(pairs, tf.argsort(pairs[:, 0]))
    senders, receivers = pairs[:, 0], pairs[:, 1]
    features = {
        "node_features": tf.concat(
            [fields["node_features"], sample["node_type"]], axis=-1
        ),
        "targets": fields["target"],
        "edge_features": define_edges(updated, senders, receivers),
    }
    if transformation is not None:
        features = transform(features, keys=tuple(features), **transformation)
    if flatten:
        features = {
            key: tf.reshape(data, [data.shape[0], -1])
            for key, data in features.items()
        }
    return dict(features, senders=senders, receivers=receivers)


@tf.function
def fix_keras_dimension(sample):
    """Wrap a disjoint graph in one Keras batch and separate its targets."""

    graph = dict(sample)
    targets = graph.pop("targets")
    if "target_nodes" not in graph:
        graph["target_nodes"] = tf.range(targets.shape[0])
    for key in ("senders", "receivers", "target_nodes"):
        graph[key] = graph[key][:, tf.newaxis]
    inputs = {key: data[tf.newaxis] for key, data in graph.items()}
    return inputs, targets[tf.newaxis]


@tf.function
def get_weight(data, num_bins=50):
    """Weight nodes inversely to the population of their joint feature bin."""

    def get_bins(values):
        edges = tf.linspace(
            tf.reduce_min(values), tf.reduce_max(values), num_bins + 1
        )
        return tfp.stats.find_bins(values, edges, dtype=tf.int32)

    bins = tf.map_fn(
        get_bins,
        tf.transpose(data),
        fn_output_signature=tf.int32,
        parallel_iterations=6,
    )
    _, bins = tf.raw_ops.UniqueV2(x=tf.transpose(bins), axis=[0])
    _, _, count = tf.unique_with_counts(bins)
    count = tf.gather(count, bins)
    frequency = 1.0 / tf.cast(count, tf.float32)
    return frequency / tf.reduce_sum(frequency)


@tf.function
def subgrapher(
    sample,
    probabilities,
    sub_nodes,
    sub_edges,
    local_receivers,
    local_senders,
    local_targets,
    node_counts,
):
    """Sample 1,000 centers and combine their disjoint neighborhoods."""

    logits = tf.reshape(tf.math.log(probabilities), [1, -1])
    centers = tf.random.categorical(logits, 1000, dtype=tf.int32)[0]
    nodes = tf.reshape(tf.gather(sub_nodes, centers), [-1])
    edges = tf.reshape(tf.gather(sub_edges, centers), [-1])
    offsets = tf.cumsum(tf.gather(node_counts, centers), exclusive=True)
    return {
        "targets": tf.gather(sample["targets"], centers),
        "node_features": tf.gather(sample["node_features"], nodes),
        "edge_features": tf.gather(sample["edge_features"], edges),
        "target_nodes": offsets + tf.gather(local_targets, centers),
        "receivers": tf.reshape(
            offsets[:, tf.newaxis] + tf.gather(local_receivers, centers), [-1]
        ),
        "senders": tf.reshape(
            offsets[:, tf.newaxis] + tf.gather(local_senders, centers), [-1]
        ),
    }


def make_subgraph_sampler(graph, batch_size, num_message_passings):
    """Index neighborhoods once per mesh and message-passing depth."""

    senders = graph["senders"].numpy()
    receivers = graph["receivers"].numpy()
    num_nodes = graph["node_features"].shape[0]
    nodes = range(num_nodes)
    edges = [
        np.flatnonzero((senders == node) | (receivers == node))
        for node in nodes
    ]
    neighbors = [receivers[senders == node] for node in nodes]
    for _ in range(num_message_passings + 1):
        edges = [
            np.unique(np.concatenate([edges[i] for i in adjacent]))
            for adjacent in neighbors
        ]

    sub_nodes, local_senders, local_receivers, local_targets = [], [], [], []
    for node, indices in enumerate(edges):
        src = senders[indices]
        dst = receivers[indices]
        labels = np.union1d(src, dst)
        sub_nodes.append(labels)
        local_senders.append(np.searchsorted(np.unique(src), src))
        local_receivers.append(np.searchsorted(np.unique(dst), dst))
        local_targets.append(np.flatnonzero(labels == node).item())

    def batch_rows(rows):
        table = tf.RaggedTensor.from_row_lengths(
            values=np.concatenate(rows, dtype=np.int32),
            row_lengths=[len(row) for row in rows],
        )
        return tf.concat([table] * batch_size, axis=0)

    graph_ids = tf.repeat(tf.range(batch_size), num_nodes)[:, tf.newaxis]
    node_counts = [len(row) for row in sub_nodes]
    return partial(
        subgrapher,
        sub_nodes=batch_rows(sub_nodes) + graph_ids * num_nodes,
        sub_edges=batch_rows(edges) + graph_ids * len(senders),
        local_senders=batch_rows(local_senders),
        local_receivers=batch_rows(local_receivers),
        local_targets=tf.constant(local_targets * batch_size, dtype=tf.int32),
        node_counts=tf.constant(node_counts * batch_size, dtype=tf.int32),
    )


def load_and_split_ds(model_dir):
    """Split a fixed shuffle of simulations before repeating them."""

    folder = Path("gnn_datasets") / model_dir
    with (folder / "meta.json").open(encoding="utf-8") as file:
        meta = json.load(file)
    dataset = tf.data.TFRecordDataset(str(folder / "data.tfrecord"))
    count = meta["total_num_samples"]
    held_out = int(count * 0.33)
    sizes = {
        "test": held_out,
        "valid": held_out,
        "train": count - 2 * held_out,
    }
    dataset = dataset.shuffle(count, seed=123, reshuffle_each_iteration=False)
    splits = {
        "test": dataset.take(held_out),
        "valid": dataset.skip(held_out).take(held_out),
        "train": dataset.skip(2 * held_out).take(sizes["train"]),
    }
    return splits, sizes, meta


def prepare_graphs(
    model_dir,
    graph_batch_size,
    frame_length,
    rotation,
    interpolation,
    max_k,
    transformation=None,
    test_all_cases=False,
    flatten=True,
):
    """Build graph streams with augmentation restricted to training."""

    datasets, sizes, meta = load_and_split_ds(model_dir)
    if test_all_cases:
        # Pool all finite knee cases before shuffling and repeating them.
        test = datasets["test"].concatenate(datasets["valid"])
        datasets["test"] = test.concatenate(datasets["train"])
        sizes["test"] = sum(sizes.values())

    for key, dataset in datasets.items():
        decoded = dataset.map(
            lambda proto: define_trajectory(parse(proto, meta))
        )
        datasets[key] = decoded.cache().shuffle(sizes[key]).repeat()

    training = partial(
        generate_frames,
        frame_length=frame_length,
        rotation=rotation,
        interpolation=interpolation,
    )
    evaluation = partial(generate_frames, frame_length=frame_length)
    selectors = {"train": training, "valid": evaluation, "test": evaluation}
    batch_sizes = graph_batch_size.copy()
    if frame_length == 1:
        # Allow frame zero for reconstruction, not zero-target validation.
        datasets["valid_dae"] = datasets["valid"]
        batch_sizes["valid_dae"] = batch_sizes["valid"]
        selectors["valid_dae"] = evaluation
        selectors["valid"] = partial(evaluation, min_start=1)

    def build(sample, max_k, batch_size=None):
        if batch_size is None:
            sample = training(sample)
        else:
            sample = graph_sum(sample, batch_size)
        return make_graph(sample, max_k, transformation, flatten)

    single = datasets["train"].map(
        partial(build, max_k=max_k), num_parallel_calls=AUTOTUNE
    )
    graphs = {}
    for key, dataset in datasets.items():
        size = batch_sizes[key]
        dataset = dataset.map(selectors[key], num_parallel_calls=AUTOTUNE)
        dataset = dataset.batch(
            size, num_parallel_calls=AUTOTUNE, drop_remainder=True
        )
        builder = partial(
            build, max_k=max_k if key == "train" else 0.0, batch_size=size
        )
        graphs[key] = dataset.map(builder, num_parallel_calls=AUTOTUNE)
    return graphs, single


class TopKLoss(tf.keras.losses.Loss):
    """Average the largest per-node mean absolute errors."""

    def __init__(self, k):
        super().__init__()
        self.k = max(1, k)

    def call(self, y_true, y_pred):
        node_mae = tf.reduce_mean(tf.abs(y_pred - y_true), axis=-1)
        return tf.reduce_mean(
            tf.math.top_k(node_mae, self.k, sorted=False).values
        )


class WeightedLoss(tf.keras.losses.Loss):
    def __init__(self):
        super().__init__()
        self.weight = None

    def call(self, y_true, y_pred):
        node_mse = tf.keras.losses.mean_squared_error(y_true, y_pred)
        return tf.reduce_sum(node_mse * self.weight) / tf.reduce_sum(
            self.weight
        )


class LinearIncreaseScheduler(
    tf.keras.optimizers.schedules.LearningRateSchedule
):
    def __init__(self, initial_lr, final_lr, total_steps):
        super().__init__()
        self.initial_lr = initial_lr
        self.final_lr = final_lr
        self.total_steps = total_steps

    def __call__(self, step):
        fraction = tf.minimum(step / self.total_steps, 1.0)
        return self.initial_lr + fraction * (self.final_lr - self.initial_lr)


class MLP(Layer):
    """Build a SELU multilayer perceptron with an optional linear readout."""

    def __init__(self, latent_size, num_layers, output_size=None):
        super().__init__()
        self.layers = [
            Dense(
                latent_size,
                activation="selu",
                kernel_initializer="lecun_normal",
            )
            for _ in range(num_layers)
        ]
        if output_size is not None:
            self.layers.append(
                Dense(output_size, kernel_initializer="lecun_normal")
            )

    def call(self, inputs):
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs


def _target_outputs(nodes, inputs):
    """Keep all nodes for full graphs and only centers for subgraphs."""

    targets = inputs["target_nodes"][0, :, 0]
    mask = tf.tensor_scatter_nd_update(
        tf.zeros_like(nodes[:, 0], dtype=tf.bool),
        tf.reshape(targets, [-1, 1]),
        tf.ones_like(targets, dtype=tf.bool),
    )
    return tf.boolean_mask(nodes, mask)[tf.newaxis]


class ModelTools:
    """Train and restore loss-specific autoencoders and graph predictors."""

    def __init__(
        self,
        model_dir,
        graph_batch_size,
        frame_length,
        transformation,
        rotation=False,
        interpolation=False,
        max_k=0.0,
        test_all_cases=False,
        folder_name="res",
    ):
        self.frame_length = frame_length
        self.max_k = max_k
        self.graph_batch_size = graph_batch_size
        self.folder = Path(folder_name)
        self.encoder = None
        graphs, self.single_graph = prepare_graphs(
            model_dir=model_dir,
            graph_batch_size=graph_batch_size,
            frame_length=frame_length,
            transformation=transformation,
            rotation=rotation,
            interpolation=interpolation,
            max_k=max_k,
            test_all_cases=test_all_cases,
        )
        self.ds = {
            key: dataset.map(fix_keras_dimension, num_parallel_calls=AUTOTUNE)
            for key, dataset in graphs.items()
        }
        self.ds["train_sample"] = graphs["train"]
        for key in ("train_sample", "train", "valid"):
            self.ds[key] = self.ds[key].prefetch(AUTOTUNE)

    def prepare_ds(self, num_message_passings):
        """Reset neighborhood indexing when moving from DAE to predictors."""

        self.num_message_passings = num_message_passings
        self.subgrapher_func = None

    def initialize_training(
        self,
        compression_ratio,
        exp_num,
        loss_type,
        model_type,
        lr=0.1,
        main_patience=2,
        patience=100,
        noise_std=0.01,
        num_layers=1,
    ):
        validation = self.ds["valid"]
        if model_type == "dae":
            validation = self.ds.get("valid_dae", validation)
        x_valid, y_valid = next(iter(validation))
        width = x_valid["node_features"].shape[-1]
        latent_size = int(width // compression_ratio)

        if model_type == "dae":
            self.make_dae(latent_size, num_layers)
            y_valid = x_valid["node_features"]
        else:
            self.make_gnn(latent_size, num_layers, model_type)
            if model_type == "combined":
                x_valid = dict(
                    x_valid, node_features=self.encoder(x_valid)[tf.newaxis]
                )

        if loss_type.endswith("_weight"):
            self.loss_func = WeightedLoss()
        elif loss_type == "top_10":
            num_nodes = self.ds["train"].element_spec[-1].shape[1]
            self.loss_func = TopKLoss(num_nodes // 10)
        else:
            self.loss_func = tf.keras.losses.MeanSquaredError()
        if loss_type.endswith("_subgraph") and self.subgrapher_func is None:
            self.subgrapher_func = make_subgraph_sampler(
                next(iter(self.single_graph)),
                self.graph_batch_size["train"],
                self.num_message_passings,
            )

        self.recorded_data = {
            "model_type": model_type,
            "frame_length": self.frame_length,
            "exp_num": exp_num,
            "weight_sharing": False,
            "num_message_passings": self.num_message_passings,
            "latent_size": latent_size,
            "loss_type": loss_type,
            "patience": patience,
            "main_patience": main_patience,
            "compression_ratio": compression_ratio,
            "mse_train": [],
            "mse_valid": [],
            "max_error_valid": [],
            "lr": lr,
            "num_layers": num_layers,
            "graph_batch_size": self.graph_batch_size["train"],
            "maxK": self.max_k,
            "noise_std": 0.0 if model_type == "combined" else noise_std,
        }
        self.x_valid, self.y_valid = x_valid, y_valid
        self.model_type = model_type
        self.noise_std = noise_std
        self.lr = lr
        self.loss_type = loss_type
        self.patience = patience
        self.main_patience = main_patience

    def _inputs(self, encoded_width=None):
        inputs = {}
        for key, spec in self.ds["train"].element_spec[0].items():
            width = spec.shape[-1]
            if key == "node_features" and encoded_width is not None:
                width = encoded_width
            inputs[key] = Input(
                shape=(None, width), dtype=spec.dtype, name=key
            )
        return inputs

    def make_gnn(self, latent_size, num_layers, model_type):
        """Build residual message passing with distinct weights per pass."""

        if not self.num_message_passings:
            raise ValueError("A GNN requires at least one message pass.")
        if model_type == "combined" and self.encoder is None:
            raise ValueError(
                "Load the corresponding DAE before the combined model."
            )

        inputs = self._inputs(
            latent_size if model_type == "combined" else None
        )
        senders = inputs["senders"][0, :, 0]
        receivers = inputs["receivers"][0, :, 0]
        num_nodes = tf.shape(inputs["node_features"][0])[0]
        output_size = self.ds["train"].element_spec[1].shape[-1]
        nodes = MLP(latent_size, num_layers)(inputs["node_features"][0])
        edges = MLP(latent_size, num_layers)(inputs["edge_features"][0])
        for _ in range(self.num_message_passings):
            incoming = tf.math.unsorted_segment_mean(
                edges, receivers, num_nodes
            )
            endpoints = [
                tf.gather(nodes, senders),
                tf.gather(nodes, receivers),
            ]
            node_update = MLP(latent_size, num_layers)(
                tf.concat([nodes, incoming], axis=-1)
            )
            edge_update = MLP(latent_size, num_layers)(
                tf.concat([edges, *endpoints], axis=-1)
            )
            edges += edge_update
            nodes += node_update

        outputs = MLP(latent_size, num_layers, output_size)(nodes)
        self.model = Model(inputs, _target_outputs(outputs, inputs))

    def make_dae(self, bottleneck_dim, num_layers):
        """Build a denoising autoencoder and retain its encoder."""

        inputs = self._inputs()
        x = inputs["node_features"][0]
        width = x.shape[-1]
        dense_args = {
            "activation": "selu",
            "kernel_initializer": "lecun_normal",
        }
        for units in (width, bottleneck_dim):
            for _ in range(num_layers):
                x = Dense(units, **dense_args)(x)
        self.encoder = Model(inputs, x)

        decoder_input = Input(shape=(bottleneck_dim,))
        x = decoder_input
        for _ in range(num_layers):
            x = Dense(width, **dense_args)(x)
        decoded = Dense(width, kernel_initializer="lecun_normal")(x)
        decoder = Model(decoder_input, decoded)
        outputs = decoder(self.encoder(inputs))
        self.model = Model(inputs, _target_outputs(outputs, inputs))

    def _training_batch(self, sample):
        """Choose weights or centers once per batch before training."""

        if self.model_type == "dae":
            sample["targets"] = sample["node_features"]
        if self.model_type in ("dae", "gnn"):
            features = sample["node_features"]
            sample["node_features"] = features + tf.random.normal(
                features.shape, stddev=self.noise_std
            )

        x, y = fix_keras_dimension(sample)
        if self.model_type == "combined":
            x["node_features"] = self.encoder(x)[tf.newaxis]

        if self.loss_type.startswith("static_"):
            weights = get_weight(y[0], num_bins=2)
        elif self.loss_type.startswith("dynamic_"):
            error = tf.abs(y[0] - self.model(x)[0])
            weights = get_weight(tf.reduce_mean(error, axis=-1, keepdims=True))
        else:
            return x, y

        if self.loss_type.endswith("_weight"):
            self.loss_func.weight = weights
        else:
            x, y = fix_keras_dimension(self.subgrapher_func(sample, weights))
            if self.model_type == "combined":
                x["node_features"] = self.encoder(x)[tf.newaxis]
        return x, y

    def _train_step(self, x, y, optimizer, k_valid):
        with tf.GradientTape() as tape:
            loss = self.loss_func(y[0], self.model(x)[0])
        variables = self.model.trainable_variables
        gradients = tape.gradient(loss, variables)
        optimizer.apply_gradients(zip(gradients, variables, strict=True))

        prediction = self.model(self.x_valid)[0]
        errors = tf.reshape(tf.abs(prediction - self.y_valid[0]), [-1])
        worst = tf.math.top_k(errors, k=k_valid, sorted=False)
        max_error = tf.reduce_mean(worst.values)
        mse = tf.keras.metrics.mean_squared_error
        train_mse = tf.reduce_mean(mse(y[0], self.model(x)[0]))
        valid_mse = tf.reduce_mean(mse(self.y_valid[0], prediction))
        return loss, train_mse, valid_mse, max_error

    def fit(self, max_epochs=100):
        """Select weights by validation error after one baseline step."""

        if max_epochs < 1 or self.patience < 1:
            raise ValueError("Epoch count and patience must both be positive.")
        k_valid = tf.reshape(self.y_valid, [-1]).shape[-1] // 100
        schedule = LinearIncreaseScheduler(
            self.lr / 10, self.lr, self.patience
        )
        best_error = math.inf
        stale_epochs = 0
        start_time = time.time()
        batches = self.ds["train_sample"].take(max_epochs)
        for epoch, sample in enumerate(batches, start=1):
            x, y = self._training_batch(sample)
            optimizer = tf.keras.optimizers.Adam()
            step = stale_steps = 0
            while stale_steps < self.patience:
                rate = schedule(step)
                optimizer.learning_rate.assign(rate)
                loss, train_mse, valid_mse, error = self._train_step(
                    x, y, optimizer, k_valid
                )
                if epoch == 1 or error < 0.99 * best_error:
                    best_weights = self.model.get_weights()
                    best_error = error
                    best_train, best_valid = train_mse, valid_mse
                    stale_steps = stale_epochs = 0
                    if epoch == 1:
                        break
                elif error > 2 * best_error:
                    self.model.set_weights(best_weights)
                    train_mse, valid_mse = best_train, best_valid
                    break
                else:
                    stale_steps += 1
                step += 1
                print(
                    f"Epoch {epoch}/{max_epochs} step {step}: lr={rate:.7f} "
                    f"loss={loss:.4f} valid={valid_mse:.4f} "
                    f"max={error:.4f} best={best_error:.4f} "
                    f"stale={stale_steps}"
                )

            self.recorded_data["mse_train"].append(train_mse)
            self.recorded_data["mse_valid"].append(valid_mse)
            self.recorded_data["max_error_valid"].append(best_error)
            if epoch == 1:
                continue
            if stale_epochs > self.main_patience:
                schedule.initial_lr /= 10
                schedule.final_lr /= 10
                stale_epochs = 0
            else:
                stale_epochs += 1
            if schedule.initial_lr < 1e-5:
                break

        self.recorded_data["time"] = time.time() - start_time
        self.model.set_weights(best_weights)

    def store_data(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        data = self.recorded_data
        stem = f"params_{self.loss_type}_{data['exp_num']}_{self.model_type}"
        path = self.folder / stem
        for key in ("mse_valid", "mse_train", "max_error_valid"):
            data[key] = tf.stack(data[key]).numpy().tolist()
        with path.with_suffix(".pkl").open("wb") as file:
            pickle.dump(data, file)
        if self.model_type == "combined":
            self.encoder.save_weights(f"{path}_rom.h5")
            self.model.save_weights(f"{path}_gnn.h5")
        else:
            self.model.save_weights(f"{path}.h5")

    def load_data(self, loss_type, exp_num, model_type):
        path = self.folder / f"params_{loss_type}_{exp_num}_{model_type}"
        with path.with_suffix(".pkl").open("rb") as file:
            data = pickle.load(file)
        width, layers = data["latent_size"], data["num_layers"]
        if model_type in ("dae", "combined"):
            self.make_dae(width, layers)
            if model_type == "combined":
                self.encoder.load_weights(f"{path}_rom.h5")
        if model_type != "dae":
            self.make_gnn(width, layers, model_type)
        suffix = "_gnn.h5" if model_type == "combined" else ".h5"
        self.model.load_weights(f"{path}{suffix}")
        self.recorded_data = data
        return data
