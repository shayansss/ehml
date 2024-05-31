"""Plot knee pointwise errors on cartilage nodes in Abaqus/CAE 2021."""

import os
import pickle
import random
import string
import tempfile

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from abaqus import session
from abaqusConstants import CONTOURS_ON_DEF, NODAL, OFF, PNG, SCALAR
from displayGroupOdbToolset import LeafFromOdbElementMaterials

from simulation import FieldTools, open_database, open_odb

LOSSES = (
    ("dynamic_subgraph", "Dynamic subgraphing"),
    ("static_subgraph", "Static subgraphing"),
    ("dynamic_weight", "Dynamic weighting"),
    ("static_weight", "Static weighting"),
    ("top_10", "Maximal loss"),
    ("mse", "L2 loss"),
)
COLUMNS = (
    ("With augmentation", 2),
    ("Without augmentation", 2),
    ("With augmentation", 5),
    ("Without augmentation", 5),
)


def mean_errors(results, augmentation, passes, loss):
    """Average a method over compression ratios and both predictor types."""

    errors = [
        scores[loss]
        for config, groups in results.items()
        if config.endswith("passings: %d" % passes)
        for scores in groups[augmentation].values()
    ]
    if not errors:
        raise ValueError(
            "No results for %s, %d passes." % (augmentation, passes)
        )
    return np.mean(errors, axis=0)


def add_error_field(errors):
    """Average repeated graphs and add one PMSE value per cartilage node."""

    name = "".join(random.choice(string.ascii_letters) for _ in range(10))
    with open_odb("knee.odb", read_only=False) as odb:
        fields = FieldTools(odb)
        labels = fields.node_labels("S")
        per_graph = errors.reshape(-1, len(labels))
        values = per_graph.mean(axis=0)[:, np.newaxis]
        field = fields.frames[0].FieldOutput(
            name=name, description="PMSE", type=SCALAR
        )
        field.addData(
            position=NODAL,
            instance=fields.instance,
            labels=labels,
            data=values,
        )
        odb.save()
    return name


def render_field(name, image_path):
    with open_odb("knee.odb") as odb:
        viewport = session.viewports["Viewport: 1"]
        viewport.setValues(displayedObject=odb)
        viewport.makeCurrent()
        display = viewport.odbDisplay
        leaf = LeafFromOdbElementMaterials(elementMaterials=("CAR",))
        display.displayGroup.replace(leaf=leaf)
        display.setFrame(step=1, frame=0)
        display.display.setValues(plotState=CONTOURS_ON_DEF)
        display.setPrimaryVariable(variableLabel=name, outputPosition=NODAL)
        viewport.viewportAnnotationOptions.setValues(
            triad=OFF,
            legend=OFF,
            title=OFF,
            state=OFF,
            annotations=OFF,
            compass=OFF,
        )
        viewport.view.fitView()
        display.contourOptions.setValues(
            minValue=0,
            maxValue=2,
            maxAutoCompute=OFF,
            minAutoCompute=OFF,
            outsideLimitsAboveColor="#FF0000",
        )
        session.pngOptions.setValues(imageSize=(2000, 1123))
        session.printOptions.setValues(vpDecorations=OFF, reduceColors=False)
        session.printToFile(
            fileName=image_path, format=PNG, canvasObjects=(viewport,)
        )
    return mpimg.imread(image_path)[150:-150, 550:-500]


def main():
    open_database()
    with open("results.pkl", "rb") as file:
        results = pickle.load(file)

    fig, axes = plt.subplots(len(LOSSES), len(COLUMNS), figsize=(24, 30))
    folder = tempfile.mkdtemp()
    image_path = os.path.join(folder, "result.png")
    try:
        for row, (loss, label) in enumerate(LOSSES):
            for col, (augmentation, passes) in enumerate(COLUMNS):
                errors = mean_errors(results, augmentation, passes, loss)
                field = add_error_field(errors)
                ax = axes[row, col]
                ax.imshow(render_field(field, image_path))
                ax.axis("off")
                if row == 0:
                    ax.set_title(
                        "%s\nand %d message passings" % (augmentation, passes),
                        fontsize=25,
                        pad=20,
                        fontweight="bold",
                    )
                if col == 0:
                    ax.text(
                        -0.08,
                        0.5,
                        label,
                        transform=ax.transAxes,
                        rotation="vertical",
                        va="center",
                        ha="center",
                        fontsize=25,
                        fontweight="bold",
                    )
        fig.tight_layout()
        fig.savefig("3d_inductive.pdf", dpi=600)
    finally:
        plt.close(fig)
        if os.path.exists(image_path):
            os.remove(image_path)
        os.rmdir(folder)


if __name__ == "__main__":
    main()
