"""Generate synchronized tissue and knee simulations in Abaqus/CAE 2021."""

from __future__ import print_function

import json
import os
import time
from contextlib import contextmanager
from copy import deepcopy
from shutil import copyfile, rmtree

import abaqus
import mesh
import numpy as np
from abaqusConstants import (
    ABORTED,
    AVERAGED_AT_NODES,
    C3D8,
    C3D8P,
    COMPLETED,
    DIRECT,
    INSTANTANEOUS,
    INTEGRATION_POINT,
    INTEGRATION_POINTS,
    INV3,
    LINEAR,
    MAGNITUDE,
    MAX_PRINCIPAL,
    MID_PRINCIPAL,
    MIN_PRINCIPAL,
    MISES,
    NODAL,
    OFF,
    ON,
    PARABOLIC,
    PRESS,
    RAMP,
    SET,
    SINGLE,
    STANDARD,
    STEP,
    TENSOR_3D_FULL,
    TERMINATED,
    TRESCA,
    UNIFORM,
    UNSET,
    UNSYMMETRIC,
    VECTOR,
)
from scipy.interpolate import CubicSpline
from scipy.spatial import KDTree

MODEL = "tissue"  # Choose "tissue" or "knee" before running the script.
WORK_DIR = r"C:\Temp\DA"
EQ_STEP = "EQ"
LOAD_STEP = "LOAD"
CARTILAGE_NODES = "ARTICULAR_CARTILAGE_NODES"
CARTILAGE_ELEMENTS = "ARTICULAR_CARTILAGE_ELEMENTS"
ELEMENT_EDGES = np.array(
    [
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 1],
        [5, 6],
        [6, 7],
        [7, 8],
        [8, 5],
        [1, 5],
        [2, 6],
        [4, 8],
        [3, 7],
    ]
)
INVARIANTS = (
    "inv3",
    "press",
    "mises",
    "minPrincipal",
    "midPrincipal",
    "maxPrincipal",
)
GAG_COEFFICIENTS = (
    0.005,
    0.01,
    0.025,
    0.035,
    0.042,
    0.048,
    0.053,
    0.058,
    0.06,
    0.06,
)


def open_database():
    # Register CAE commands invoked through model and assembly objects.
    import assembly  # noqa: F401
    import job  # noqa: F401
    import part  # noqa: F401
    import step  # noqa: F401

    os.chdir(WORK_DIR)
    abaqus.openMdb(pathName="fea.cae")


@contextmanager
def open_odb(name, read_only=True):
    """Retry opening a newly written ODB once and close it after use."""

    try:
        odb = abaqus.session.openOdb(name=name, readOnly=read_only)
    except (IOError, OSError, abaqus.AbaqusException) as error:
        print("Retrying %s: %s" % (name, error))
        odb = abaqus.session.openOdb(name=name, readOnly=read_only)
    try:
        yield odb
    finally:
        odb.close()


def job_submit(job_name, raise_on_error=False):
    """Insert SDVINI initialization, submit a job and wait for its status."""

    odb_name = job_name + ".odb"
    status_file = job_name + ".sta"
    lock = job_name + ".lck"
    if os.path.exists(lock):
        raise RuntimeError("Job lock already exists: %s" % lock)
    if odb_name in abaqus.session.odbs:
        abaqus.session.odbs[odb_name].close()
    if os.path.exists(status_file):
        try:
            os.remove(status_file)
        except OSError as error:
            print("Retrying removal of %s in 30 s: %s" % (status_file, error))
            time.sleep(30)
            os.remove(status_file)

    analysis = abaqus.mdb.jobs[job_name]
    keywords = abaqus.mdb.models[analysis.model].keywordBlock
    keywords.setValues(edited=0)
    keywords.synchVersions(storeNodesAndElements=False)
    marker = "** " + "-" * 64 + "\n** \n** STEP:"
    for index, block in enumerate(keywords.sieBlocks):
        if block.startswith(marker):
            keywords.insert(
                index - 1, "\n*INITIAL CONDITIONS, TYPE=SOLUTION, USER"
            )
            break
    else:
        raise RuntimeError(
            "Cannot locate first step for SDVINI in %s" % job_name
        )

    analysis.setValues(
        nodalOutputPrecision=SINGLE,
        userSubroutine=os.path.join(os.getcwd(), "subroutines.for"),
        numCpus=1,
        numGPUs=0,
    )
    try:
        analysis.submit(consistencyChecking=ON)
        print("Submitted %s" % job_name)
        # Wait for lock creation before polling, even for very short jobs.
        while not os.path.exists(lock):
            if analysis.status in (ABORTED, COMPLETED, TERMINATED):
                break
            time.sleep(2)

        position = 0
        while os.path.exists(lock):
            time.sleep(5)
            if os.path.exists(status_file):
                try:
                    with open(status_file) as stream:
                        stream.seek(position)
                        for line in stream.readlines():
                            print(line.strip())
                        position = stream.tell()
                except (IOError, OSError) as error:
                    print("Cannot read %s: %s" % (status_file, error))
        # Refresh CAE job status after the solver releases its lock.
        analysis.waitForCompletion()
        status = str(analysis.status)
    except abaqus.AbaqusException as error:
        analysis.waitForCompletion()
        if raise_on_error:
            raise
        print("Job %s failed: %s" % (job_name, error))
        while os.path.exists(lock):
            time.sleep(10)
        status = "ERROR"
    time.sleep(5)
    return status


def copy_model(name, source):
    abaqus.mdb.Model(name=name, objectToCopy=abaqus.mdb.models[source])


def unit_vector(vector):
    norm = np.linalg.norm(vector)
    if norm == 0:
        vector += 1e-6
        norm = np.linalg.norm(vector)
    return vector / norm


def _integration_data(frame, region, fields, dtype):
    """Prepend element and integration point labels to scalar SDV columns."""

    columns = []
    for field in fields:
        subset = frame.fieldOutputs[field].getSubset(
            region=region, position=INTEGRATION_POINT
        )
        if not columns:
            columns.append([v.elementLabel for v in subset.values])
            columns.append([v.integrationPoint for v in subset.values])
        columns.append([v.data for v in subset.values])
    return np.array(columns, dtype=dtype).T


def _cartilage_points(frame, instance, key):
    """Find normalized depth and a local basis at each integration point."""

    def surface(prefix):
        region = instance.nodeSets[prefix + key]
        coords = frame.fieldOutputs["COORD"].getSubset(
            region=region, position=NODAL
        )
        return np.array([v.data for v in coords.values], dtype=np.float32)

    top = surface("TOP_")
    bottom = surface("BOTTOM_")
    top_tree = KDTree(top)
    bottom_tree = KDTree(bottom)
    center = np.mean(np.concatenate((top, bottom)), axis=0, dtype=np.float32)
    center += 1e-8

    coords = _integration_data(
        frame,
        instance.elementSets[key],
        ("SDV91", "SDV92", "SDV93"),
        np.float32,
    )
    points = []
    for row in coords:
        top_distance, top_id = top_tree.query(row[2:])
        bottom_distance, bottom_id = bottom_tree.query(row[2:])
        depth = top_distance / (top_distance + bottom_distance)
        normal = unit_vector(bottom[bottom_id] - top[top_id])
        transverse = unit_vector(np.cross(normal, top[top_id] - center))
        tangent = unit_vector(np.cross(transverse, normal))
        points.append(np.hstack([row[:2], depth, normal, tangent, transverse]))

    points = np.array(points, dtype=np.float32)
    depths = points[:, 2]
    points[:, 2] = (depths - depths.min()) / np.ptp(depths)
    return points


def _initial_state(point):
    """Compute material fractions and nine fibril directions."""

    depth = point[2]
    normal, tangent, transverse = point[3:6], point[6:9], point[9:12]
    gag = GAG_COEFFICIENTS[int(depth * 9)]
    collagen = 1.4 * depth**2 - 1.1 * depth + 0.59
    solid = 0.1 + 0.2 * depth
    return np.hstack(
        [
            point[:2],
            gag,
            collagen,
            solid,
            unit_vector(depth * normal + (1.0 - depth) * tangent),
            unit_vector(depth * normal - (1.0 - depth) * tangent),
            normal,
            tangent,
            transverse,
            unit_vector(normal + tangent + transverse),
            unit_vector(-normal + tangent + transverse),
            unit_vector(normal - tangent + transverse),
            unit_vector(normal + tangent - transverse),
        ]
    )


def _set_sdv_mode(mode):
    with open(os.path.join("txt", "DATA.txt"), "w") as file:
        file.write("%d\n" % mode)


def _write_state(data):
    """Write integration point IDs and SDVs in SDVINI input order."""

    for element in np.unique(data[:, 0]):
        np.savetxt(
            os.path.join("txt", "%i.txt" % element),
            data[data[:, 0] == element, 1:],
            delimiter=",",
            fmt="%10.7f",
        )


def _read_state(odb, frame_index):
    """Read fractions and updated directions for the next forward solve."""

    instance = list(odb.rootAssembly.instances.values())[0]
    region = instance.elementSets[CARTILAGE_ELEMENTS]
    frame = odb.steps[EQ_STEP].frames[frame_index]
    numbers = tuple(range(1, 4)) + tuple(range(16, 43))
    fields = ["SDV%d" % number for number in numbers]
    return _integration_data(frame, region, fields, float)


class Prestress(object):
    """Initialize cartilage material and iterate inverse and forward solves."""

    def __init__(self, model_name):
        self.lf_name = model_name
        self.hf_name = model_name + "-withEQ"
        self.inverse_name = model_name + "-Inverse"
        model = abaqus.mdb.models[model_name]
        step = model.steps[EQ_STEP]
        if step.suppressed:
            step.resume()
        variables = set(step.fieldOutputRequestStates[EQ_STEP].variables)
        variables.update(("LE", "U", "UR", "SDV", "COORD"))
        model.fieldOutputRequests[EQ_STEP].setValues(
            variables=tuple(variables)
        )
        copy_model(model_name + "-Backup", model_name)

    @staticmethod
    def _set_umat_key(model, key):
        model.fieldOutputRequests[EQ_STEP].setValues(
            position=INTEGRATION_POINTS
        )
        model.sections["CAR"].setValues(material="CAR_UMAT", thickness=None)
        material = model.materials["CAR_UMAT"]
        material.Depvar(n=200)
        properties = deepcopy(material.userMaterial.mechanicalConstants)
        properties[2] = key
        material.userMaterial.setValues(mechanicalConstants=properties)

    @staticmethod
    def _activate_steps(model, equilibrium_only):
        for name, step in model.steps.items():
            if name == "Initial":
                continue
            if equilibrium_only and name != EQ_STEP:
                step.suppress()
            else:
                step.resume()

    def initialize_params(self, cartilage_sets):
        copy_model(self.lf_name, self.lf_name + "-Backup")
        if os.path.exists("txt"):
            rmtree("txt")
        os.makedirs("txt")
        _set_sdv_mode(0)
        model = abaqus.mdb.models[self.lf_name]
        self._set_umat_key(model, 0.0)
        self._activate_steps(model, equilibrium_only=True)
        if job_submit(self.lf_name, raise_on_error=True) != "COMPLETED":
            raise RuntimeError("Material initialization did not complete.")

        with open_odb(self.lf_name + ".odb") as odb:
            frame = odb.steps[EQ_STEP].frames[0]
            instance = list(odb.rootAssembly.instances.values())[0]
            rows = []
            for key in cartilage_sets:
                points = _cartilage_points(frame, instance, key)
                rows.extend(_initial_state(point) for point in points)
        _write_state(np.array(rows, dtype=np.float32))
        _set_sdv_mode(1)
        self._activate_steps(model, equilibrium_only=False)
        self._set_umat_key(model, 1.0)
        print("Material initialization completed.")

    def _prepare_inverse(self):
        model = abaqus.mdb.models[self.lf_name]
        self._set_umat_key(model, 1.0)
        self._activate_steps(model, equilibrium_only=True)
        assembly = model.rootAssembly
        nodes = assembly.sets[CARTILAGE_NODES].nodes
        self.node_names = ["TEMP-%d" % (i + 1) for i in range(len(nodes))]
        for i, name in enumerate(self.node_names):
            assembly.Set(nodes=(nodes[i : i + 1],), name=name)

        for name in (self.hf_name, self.inverse_name):
            copy_model(name, self.lf_name)
            abaqus.mdb.Job(
                name=name, objectToCopy=abaqus.mdb.jobs[self.lf_name]
            )
            abaqus.mdb.jobs[name].setValues(model=name)
        inverse = abaqus.mdb.models[self.inverse_name]
        for condition in inverse.boundaryConditions.values():
            condition.suppress()
        for name in self.node_names:
            inverse.VelocityBC(
                name=name,
                createStepName="Initial",
                region=inverse.rootAssembly.sets[name],
                v1=SET,
                v2=SET,
                v3=SET,
                amplitude=UNSET,
                localCsys=None,
                distributionType=UNIFORM,
                fieldName="",
            )

    def _coordinates(self, odb, frame_index):
        instance = list(odb.rootAssembly.instances.values())[0]
        frame = odb.steps[EQ_STEP].frames[frame_index]
        field = frame.fieldOutputs["COORD"]
        coords = []
        for name in self.node_names:
            subset = field.getSubset(
                region=instance.nodeSets[name], position=NODAL
            )
            coords.append(subset.values[0].data)
        return np.array(coords, dtype=float)

    def _residual(self, initial):
        with open_odb(self.hf_name + ".odb") as odb:
            displacement = self._coordinates(odb, -1) - initial
        return np.linalg.norm(displacement.ravel()), displacement

    def _edit_nodes(self, model_name, displacement):
        assembly = abaqus.mdb.models[model_name].rootAssembly
        for name, (x, y, z) in zip(self.node_names, displacement.tolist()):
            assembly.editNode(
                nodes=assembly.sets[name].nodes[0],
                offset1=-x,
                offset2=-y,
                offset3=-z,
                projectToGeometry=OFF,
            )

    def _inverse_run(self, displacement):
        conditions = abaqus.mdb.models[self.inverse_name].boundaryConditions
        for name, (x, y, z) in zip(self.node_names, displacement.tolist()):
            conditions[name].setValuesInStep(
                stepName=EQ_STEP, v1=-x, v2=-y, v3=-z
            )
        _set_sdv_mode(-1)
        try:
            return job_submit(self.inverse_name)
        finally:
            _set_sdv_mode(1)

    def run_prestress_optimizer(self, max_iterations=50, error_limit=1e-3):
        """Retain only converged trials that do not increase residual norm."""

        self._prepare_inverse()
        if job_submit(self.lf_name, raise_on_error=True) != "COMPLETED":
            raise RuntimeError("Initial prestress solve did not complete.")

        with open_odb(self.lf_name + ".odb") as odb:
            initial = self._coordinates(odb, 0)
            accepted_state = _read_state(odb, 0)
        copyfile(self.lf_name + ".odb", self.hf_name + ".odb")
        previous_error, accepted_residual = self._residual(initial)
        zeta = 1.0
        converged = False
        for iteration in range(2, max_iterations + 1):
            displacement = zeta * accepted_residual
            copy_model(self.hf_name + "-Backup", self.hf_name)
            self._edit_nodes(self.hf_name, displacement)
            copy_model(self.inverse_name + "-Backup", self.inverse_name)
            error = None
            if self._inverse_run(displacement) == "COMPLETED":
                self._edit_nodes(self.inverse_name, displacement)
                with open_odb(self.inverse_name + ".odb") as odb:
                    trial_state = _read_state(odb, -1)
                _write_state(trial_state)
                if job_submit(self.hf_name) == "COMPLETED":
                    error, trial_residual = self._residual(initial)

            print("Step %d | Error: %s | Zeta: %s" % (iteration, error, zeta))
            if error is not None and error <= previous_error:
                if error < error_limit:
                    converged = True
                    break
                accepted_residual = trial_residual
                accepted_state = trial_state
                previous_error = error
            else:
                # Restore both geometries and SDVs before reducing step size.
                _write_state(accepted_state)
                for name in (self.hf_name, self.inverse_name):
                    copy_model(name, name + "-Backup")
                zeta /= 4.0
                if zeta < 0.0001:
                    break

        models = abaqus.mdb.models
        for name in (self.hf_name, self.lf_name):
            self._activate_steps(models[name], equilibrium_only=False)
        del models[self.hf_name + "-Backup"]
        del models[self.inverse_name]
        del models[self.inverse_name + "-Backup"]
        del abaqus.mdb.jobs[self.inverse_name]
        for node in self.node_names:
            for name in (self.hf_name, self.lf_name):
                del models[name].rootAssembly.sets[node]
        if not converged:
            raise RuntimeError("Prestressing did not converge.")
        print("Prestressing completed.")


class ArrayWriter(object):
    """Append per-simulation arrays and describe their shapes in meta.json."""

    def __init__(self, main_dir, sub_dir):
        self.folder = os.path.join(main_dir, sub_dir)
        if os.path.exists(self.folder):
            rmtree(self.folder)
        os.makedirs(self.folder)
        self.sample_num = 1
        self.arrays = {}
        self.dicts = {}
        self.seen = {}

    def record_csv(self, data):
        for name, values in data.items():
            path = os.path.join(self.folder, name + ".csv")
            with open(path, "w") as file:
                np.savetxt(file, values, delimiter=",")

    def store_data(self, key, array):
        if self.sample_num > 1 and key not in self.seen:
            raise ValueError("New field after first simulation: %s" % key)
        if self.seen.get(key):
            if not all(self.seen.values()):
                raise ValueError(
                    "Repeated field before case is complete: %s" % key
                )
            self.sample_num += 1
            self.seen = dict.fromkeys(self.seen, False)
        self.seen[key] = True

        if isinstance(array, dict):
            self.dicts[key] = [int(i) for i in array]
            for i, values in array.items():
                self._store_array("%s_%s" % (key, i), values)
        else:
            self._store_array(key, array)

    def _store_array(self, key, array):
        if array.ndim < 2:
            raise ValueError("Expected entity and frame axes for %s" % key)
        if array.dtype == np.float64:
            array = array.astype(np.float32)
        elif array.dtype == np.int64:
            array = array.astype(np.int32)

        mode = "ab"
        if key not in self.arrays:
            frames = 1 if array.shape[1] == 1 else -1
            self.arrays[key] = {
                "shape": (array.shape[0], frames) + array.shape[2:],
                "ndim": array.ndim,
                "dtype": array.dtype.name,
            }
            mode = "wb"
        with open(os.path.join(self.folder, key + ".npy"), mode) as file:
            np.save(file, array.reshape(-1))

    def store_meta(self):
        meta = {
            "arrays": self.arrays,
            "dicts": self.dicts,
            "array_names": list(self.arrays),
            "total_num_samples": self.sample_num,
        }
        with open(os.path.join(self.folder, "meta.json"), "w") as file:
            json.dump(meta, file, indent=2)


class FieldTools(object):
    """Select synchronized load frames and export nodal fields."""

    def __init__(self, odb, job_status="COMPLETED", writer=None, main_name=""):
        self.instance = odb.rootAssembly.instances["PART-1-1"]
        self.region = self.instance.nodeSets[CARTILAGE_NODES]
        self.prefix = main_name + "_" if main_name else ""
        self.writer = writer
        self.frames = []
        self.relative_times = {}
        times = []
        steps = odb.steps
        base_time = 0.0
        if EQ_STEP in steps:
            base_time = max(
                0.0, steps[EQ_STEP].totalTime + steps[EQ_STEP].timePeriod
            )
        for step in steps.values():
            if step.name == EQ_STEP:
                continue
            initial_time = step.totalTime - base_time
            frames = list(step.frames)
            if initial_time != 0.0:
                frames = frames[1:]
            relative = np.array([frame.frameValue for frame in frames])
            times.append(initial_time + relative)
            self.frames.extend(frames)
            if len(relative) > 1:
                self.relative_times[step.name] = relative.reshape(-1, 1)

        self.times = np.concatenate(times)
        if job_status == "ABORTED":
            # Drop the last, unconverged frame even if it has a time stamp.
            last = list(steps.keys())[-1]
            self.frames = self.frames[:-1]
            self.times = self.times[:-1]
            if last in self.relative_times:
                self.relative_times[last] = self.relative_times[last][:-1]

    def has_usable_trajectory(self, reference_times=None):
        """Check retained load frames and, for LF, corresponding HF times."""

        times = self.relative_times.get(LOAD_STEP)
        if times is None or len(times) < 3 or len(times) != len(self.frames):
            return False
        # Check for distinct samples at the interpolator's precision.
        t = self.times.astype(np.float32)
        if (
            t[-1] <= 0
            or not np.all(np.isfinite(t))
            or not np.all(np.diff(t) > 0)
        ):
            return False
        if reference_times is None:
            return True
        expected = reference_times[: len(times)]
        return times.shape == expected.shape and np.allclose(times, expected)

    def get_values(self, field, frame):
        subset = frame.fieldOutputs[field].getSubset(
            region=self.region, position=NODAL
        )
        return subset.values

    def node_labels(self, field):
        values = self.get_values(field, self.frames[-1])
        return [value.nodeLabel for value in values]

    def extract_data(self, field, component="data"):
        data = np.array(
            [
                [getattr(v, component) for v in self.get_values(field, frame)]
                for frame in self.frames
            ]
        )
        if data.ndim == 2:
            data = data[:, :, np.newaxis]
        return data.transpose(1, 0, 2)

    def make_tensor_from_sdvs(self, numbers, name):
        if len(numbers) == 6:
            tensor_type = TENSOR_3D_FULL
            invariants = (
                MISES,
                TRESCA,
                PRESS,
                INV3,
                MAX_PRINCIPAL,
                MID_PRINCIPAL,
                MIN_PRINCIPAL,
            )
        elif len(numbers) == 3:
            tensor_type = VECTOR
            invariants = (MAGNITUDE,)
        else:
            raise ValueError("Expected three vector or six tensor components.")

        fields = ["SDV%d" % number for number in numbers]
        labels = self.node_labels(fields[0])
        data = np.concatenate(
            [self.extract_data(key) for key in fields], axis=-1
        )
        # Enumerate retained frames: Abaqus frame IDs need not be sequential.
        for index, frame in enumerate(self.frames):
            field = frame.FieldOutput(
                name=name,
                description=name,
                type=tensor_type,
                validInvariants=invariants,
            )
            field.addData(
                position=NODAL,
                instance=self.instance,
                labels=labels,
                data=data[:, index],
            )

    def record_field(
        self, field, name, invariants=(), relative=False, dtype="float32"
    ):
        for component in ("data",) + invariants:
            key = self.prefix + name
            if component != "data":
                key += "_" + component
            data = self.extract_data(field, component)
            if relative:
                # Subtract each invariant's own first-frame value.
                data = data - data[:, :1]
            self.writer.store_data(key, data.astype(dtype))


class MeshTools(object):
    """Convert Abaqus node labels to graph indices and allowable edges."""

    def __init__(self, instance, node_set, writer, main_name):
        self.instance = instance
        labels = [node.label for node in instance.nodeSets[node_set].nodes]
        self.unique_labels = np.unique(labels)
        self.node_indices = self.correct_node_labels(labels)
        self.writer = writer
        self.prefix = main_name + "_"

    def correct_node_labels(self, labels):
        return np.searchsorted(self.unique_labels, labels)

    def get_nodal_indices(self, key):
        nodes = self.instance.nodeSets[key].nodes
        return self.correct_node_labels([node.label for node in nodes])

    def get_topology(self, element_set, element_edges):
        """Store directed edges grouped by sender degree."""

        indices = element_edges - 1
        indices = np.concatenate([indices, indices[:, ::-1]])
        elements = self.instance.elementSets[element_set].elements
        cells = np.array(
            [element.connectivity for element in elements], dtype=int
        )
        cells = self.correct_node_labels(cells)
        edges = np.unique(cells[:, indices].reshape(-1, 2), axis=0)
        degree = np.bincount(edges[:, 0])[edges[:, 0]]
        groups = {key: edges[degree == key] for key in np.unique(degree)}
        self.writer.store_data(
            self.prefix + "edges",
            {key: pairs[:, np.newaxis] for key, pairs in groups.items()},
        )
        senders = {key: pairs[:, 0] for key, pairs in groups.items()}
        receivers = {key: pairs[:, 1] for key, pairs in groups.items()}
        return senders, receivers

    def record_augmented_topology(self, sources, destinations, fixed_set, pos):
        fixed = self.get_nodal_indices(fixed_set)
        degrees = np.bincount(np.concatenate(list(sources.values())))
        by_width = {}
        for degree in sorted(sources):
            src = sources[degree]
            dst = destinations[degree]
            # Allow half an edge to peers and a full edge to lower degrees.
            valid = ~np.isin(src, fixed) & (degrees[dst] <= degree)
            if not np.any(valid):
                continue
            src, dst = src[valid], dst[valid]
            multiplier = np.where(degrees[dst] == degree, 1, 2)
            _, counts = np.unique(src, return_counts=True)
            width = int(counts[0])
            if not np.all(counts == width):
                raise ValueError("Inconsistent allowable edge counts.")
            src = src.reshape(-1, width)
            if not np.all(src == src[:, :1]):
                raise ValueError("Allowable edges do not share a sender.")
            by_width.setdefault(width, []).append(
                (src, dst.reshape(-1, width), multiplier.reshape(-1, width))
            )

        senders = {0: fixed.reshape(-1, 1, 1)}
        receivers = {0: np.full(senders[0].shape, -1)}
        x0 = {0: np.expand_dims(pos[fixed], axis=-2)}
        dx = {0: np.zeros_like(x0[0])}
        for width, groups in by_width.items():
            # Keep equal-width groups aligned across all three arrays.
            src, dst, multiplier = [np.vstack(rows) for rows in zip(*groups)]
            x0[width] = pos[src].transpose(0, 2, 1, 3)
            delta = pos[dst].transpose(0, 2, 1, 3) - x0[width]
            dx[width] = delta * multiplier[:, np.newaxis, :, np.newaxis] / 2.0
            senders[width] = src[:, np.newaxis, :1]
            receivers[width] = dst[:, np.newaxis]
        self.writer.store_data(self.prefix + "augmented_senders", senders)
        self.writer.store_data(self.prefix + "augmented_receivers", receivers)
        self.writer.store_data(self.prefix + "augmented_dx", dx)
        self.writer.store_data(self.prefix + "augmented_x0", x0)

    def record_node_type(self, subsets):
        """Encode interior, top and bottom nodes across cartilage parts."""

        masks = []
        for index in sorted(subsets):
            keys = subsets[index]
            if not isinstance(keys, tuple):
                keys = (keys,)
            labels = np.concatenate([self.get_nodal_indices(k) for k in keys])
            masks.append(np.isin(self.node_indices, labels))
        interior = ~np.any(masks, axis=0)
        types = np.column_stack([interior] + masks).astype(int)
        if not np.all(types.sum(axis=1) == 1):
            raise ValueError("Cartilage surface node sets overlap.")
        self.writer.store_data(self.prefix + "node_type", types[:, np.newaxis])


def make_amplitude(multipliers, duration):
    """Build a shared HF and LF amplitude table over the full load step."""

    knots = np.linspace(0, duration, len(multipliers))
    times = np.linspace(0, duration, 100)
    values = CubicSpline(knots, multipliers)(times)
    scaled = (values - values.min()) / (np.ptp(values) + 1e-8)
    return np.column_stack((times, scaled))


def _prepare_models(prestress, cartilage_sets):
    """Prestress cartilage and configure both load steps."""

    start = time.time()
    prestress.initialize_params(cartilage_sets)
    lf = abaqus.mdb.models[prestress.lf_name]
    lf.steps[EQ_STEP].resume()
    for field in lf.predefinedFields.values():
        field.resume()
    prestress.run_prestress_optimizer()
    elapsed = time.time() - start

    hf = abaqus.mdb.models[prestress.hf_name]
    lf = abaqus.mdb.models[prestress.lf_name]
    hf.SoilsStep(
        name=LOAD_STEP,
        previous=EQ_STEP,
        maintainAttributes=True,
        utol=2e10,
        creep=OFF,
        matrixStorage=UNSYMMETRIC,
    )
    lf.ViscoStep(
        name=LOAD_STEP,
        previous=EQ_STEP,
        maintainAttributes=True,
        timePeriod=10.0,
        maxNumInc=1000,
        initialInc=10.0,
        minInc=0.00001,
        maxInc=10.0,
        cetol=1e-3,
        matrixSolver=DIRECT,
        matrixStorage=UNSYMMETRIC,
        extrapolation=LINEAR,
    )
    for field in hf.predefinedFields.values():
        field.resume()
    for field in lf.predefinedFields.values():
        field.suppress()
    for field in lf.predefinedFields.values():
        field.resume()

    variables = (
        "S",
        "PE",
        "PEEQ",
        "PEMAG",
        "LE",
        "U",
        "RF",
        "CF",
        "CSTATUS",
        "CDISP",
        "COORD",
    )
    output = {
        "name": LOAD_STEP,
        "createStepName": LOAD_STEP,
        "position": AVERAGED_AT_NODES,
    }
    hf.FieldOutputRequest(
        frequency=1, variables=variables + ("SDV", "POR"), **output
    )
    hf.fieldOutputRequests[EQ_STEP].deactivate(LOAD_STEP)
    hf.TimePoint(name=LOAD_STEP, points=[[0]])
    lf.FieldOutputRequest(
        timePoint=LOAD_STEP, timeMarks=ON, variables=variables, **output
    )
    for model, code in ((hf, C3D8P), (lf, C3D8)):
        element_types = (mesh.ElemType(elemCode=code, elemLibrary=STANDARD),)
        if prestress.lf_name == "knee":
            for name in (
                "tibia_cartilage_MED",
                "femur_cartilage",
                "tibia_cartilage_LAT",
            ):
                part = model.parts[name]
                part.setElementType(
                    regions=(part.cells,),
                    elemTypes=element_types,
                )
        else:
            assembly = model.rootAssembly
            assembly.setElementType(
                regions=(assembly.instances["cartilage-1"].cells,),
                elemTypes=element_types,
            )

    lf.sections["CAR"].setValues(material="CAR", thickness=None)
    lf.materials["CAR"].elastic.setValues(moduli=INSTANTANEOUS)
    material = hf.materials["CAR_UMAT"].userMaterial
    constants = material.mechanicalConstants
    constants[2] = 1.0
    material.setValues(mechanicalConstants=constants)
    lf.fieldOutputRequests[EQ_STEP].suppress()
    hf.steps[EQ_STEP].resume()
    for field in hf.predefinedFields.values():
        field.resume()
    pore = lf.boundaryConditions["PORE"]
    if not pore.suppressed:
        pore.suppress()
    return hf, lf, elapsed


def _apply_loading(hf, lf, knee):
    if knee:
        loading = {"cf2": np.random.uniform(0, -1000)}
    else:
        loading = {
            "u1": np.random.uniform(-0.5, 0.5),
            "u2": np.random.uniform(0.0, 0.6),
            "u3": np.random.uniform(-0.5, 0.5),
            "ur1": np.random.uniform(-0.1, 0.1),
            "ur2": np.random.uniform(-0.1, 0.1),
            "ur3": np.random.uniform(-0.1, 0.1),
        }
    duration = np.random.uniform(0.001, 100)
    curve = make_amplitude(np.random.uniform(0, 1, 4), duration)
    params = {
        "matrixSolver": DIRECT,
        "matrixStorage": UNSYMMETRIC,
        "amplitude": RAMP,
        "maxNumInc": 1000,
        "minInc": 1e-6,
        "extrapolation": PARABOLIC,
        "timePeriod": duration,
        "initialInc": duration / 10.0,
        "maxInc": duration / 10.0,
    }
    hf.steps[LOAD_STEP].setValues(**params)
    for model in (lf, hf):
        model.amplitudes["amplitude"].setValues(timeSpan=STEP, data=curve)
        if knee:
            condition = model.loads["LOAD"]
        else:
            condition = model.boundaryConditions["DISP"]
        condition.setValuesInStep(stepName=LOAD_STEP, **loading)
    return params


def _export_case(hf, lf, writer, cartilage_sets):
    """Check node correspondence and export the shared FEM data schema."""

    labels = lf.extract_data("COORD", "nodeLabel")
    if not np.array_equal(labels, hf.extract_data("COORD", "nodeLabel")):
        raise ValueError("HF and LF node labels do not match.")
    topology = MeshTools(lf.instance, CARTILAGE_NODES, writer, "lf")
    indices = topology.correct_node_labels(labels[:, 0, 0])
    if not np.array_equal(topology.node_indices, indices):
        raise ValueError("Mesh and field node order do not match.")

    initial = hf.extract_data("COORD")[:, 0]
    pos = lf.extract_data("COORD")
    distances = np.sqrt(np.sum((initial[:, None] - initial) ** 2, axis=-1))
    np.fill_diagonal(distances, np.inf)
    if not np.max(np.abs(initial - pos[:, 0])) < distances.min():
        raise ValueError(
            "HF and LF node positions differ by at least one edge."
        )

    senders, receivers = topology.get_topology(
        CARTILAGE_ELEMENTS, ELEMENT_EDGES
    )
    topology.record_augmented_topology(
        senders, receivers, "UNCHANGEABLE_NODES", pos
    )
    topology.record_node_type(
        {
            1: tuple("TOP_" + key for key in cartilage_sets),
            2: tuple("BOTTOM_" + key for key in cartilage_sets),
        }
    )
    for fields in (lf, hf):
        fields.record_field("CSTATUS", "contact_status", dtype="int32")
        fields.record_field("LE", "strain", INVARIANTS)
        fields.record_field("S", "stress", INVARIANTS)

    hf.record_field("POR", "pore_pressure", relative=True)
    hf.record_field("SDV5", "gag_stress", relative=True)
    hf.make_tensor_from_sdvs(range(70, 76), "FIB")
    hf.make_tensor_from_sdvs(range(76, 82), "NONFIB")
    hf.make_tensor_from_sdvs(range(16, 19), "VEC1")
    hf.make_tensor_from_sdvs(range(19, 22), "VEC2")
    hf.make_tensor_from_sdvs(range(43, 46), "REFVEC1")
    hf.make_tensor_from_sdvs(range(46, 49), "REFVEC2")
    hf.record_field("FIB", "fibrilar_stress", INVARIANTS, relative=True)
    hf.record_field("NONFIB", "non_fibrilar_stress", INVARIANTS, relative=True)
    hf.record_field("VEC1", "vec_1")
    hf.record_field("VEC2", "vec_2")
    hf.record_field("REFVEC1", "ref_vec_1")
    hf.record_field("REFVEC2", "ref_vec_2")
    writer.store_data("hf_time", hf.times.reshape(1, -1, 1))
    writer.store_data("trajectory_length", np.array([[[len(hf.frames)]]]))


def _run_case(prestress, writer, cartilage_sets):
    hf, lf, hf_time = _prepare_models(prestress, cartilage_sets)
    params = _apply_loading(hf, lf, knee=prestress.lf_name == "knee")
    start = time.time()
    status = job_submit(prestress.hf_name)
    if status in ("ERROR", "TERMINATED"):
        print("Discarding HF job: %s" % status)
        return None

    with open_odb(prestress.hf_name + ".odb") as hf_odb:
        high = FieldTools(hf_odb, status, writer, "hf")
        if not high.has_usable_trajectory():
            print("Discarding unusable HF trajectory.")
            return None
        hf_time += time.time() - start

        # Match retained HF times without shortening the amplitude curve.
        times = high.relative_times[LOAD_STEP]
        duration = times[-1, 0]
        params["timePeriod"] = duration
        if duration < params["initialInc"]:
            params["initialInc"] = params["maxInc"] = duration
        lf.steps[LOAD_STEP].setValues(**params)
        lf.TimePoint(name=LOAD_STEP, points=times)

        start = time.time()
        status = job_submit(prestress.lf_name)
        if status in ("ERROR", "TERMINATED"):
            print("Discarding LF job: %s" % status)
            return None
        with open_odb(prestress.lf_name + ".odb") as lf_odb:
            low = FieldTools(lf_odb, status, writer, "lf")
            if not low.has_usable_trajectory(times):
                print("Discarding unusable or mismatched LF trajectory.")
                return None
            lf_time = time.time() - start
            retained = len(low.frames)
            high.frames = high.frames[:retained]
            high.times = high.times[:retained]
            _export_case(high, low, writer, cartilage_sets)
    return np.float32(hf_time), np.float32(lf_time)


def generate_dataset(model_name, case_count, cartilage_sets):
    """Record one simulation and one HF/LF timing pair per accepted case."""

    open_database()
    prestress = Prestress(model_name)
    writer = ArrayWriter("gnn_datasets", model_name)
    runtimes = {"time_hf": [], "time_lf": []}
    while len(runtimes["time_hf"]) < case_count:
        print("Sample %d of %d" % (len(runtimes["time_hf"]) + 1, case_count))
        times = _run_case(prestress, writer, cartilage_sets)
        if times is None:
            continue
        writer.store_meta()
        runtimes["time_hf"].append(times[0])
        runtimes["time_lf"].append(times[1])
    writer.record_csv(runtimes)


if __name__ == "__main__":
    if MODEL == "tissue":
        generate_dataset("Simple_3D", 50, ("FEMUR_CARTILAGE",))
    elif MODEL == "knee":
        generate_dataset(
            "knee", 6, ("FEMUR_CARTILAGE", "MED_CARTILAGE", "LAT_CARTILAGE")
        )
    else:
        raise ValueError("Unknown model: %s" % MODEL)
