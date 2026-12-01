import json
import sys
import types
import numpy as np
from PIL import Image

try:
    import pyquaternion  # noqa: F401
except ImportError:
    sys.modules.setdefault("pyquaternion", types.SimpleNamespace(Quaternion=object))

from cityscapesscripts.evaluation.evalPanopticSemanticLabeling import rgb2id
from cityscapesscripts.helpers.labels import Label
from cityscapesscripts.preparation import createPanopticImgs


def test_convert2panoptic_encodes_segment_id_above_65535(tmp_path, monkeypatch):
    gt_dir = tmp_path / "gtFine" / "val" / "testcity"
    gt_dir.mkdir(parents=True)
    dummy_png = gt_dir / "testcity_000000_000019_gtFine_instanceIds.png"
    dummy_png.touch()

    # Semantic id 66, instance 0 (>= 65536 triggers G-channel overflow without % 256).
    segment_id = 66000
    custom_label = Label("custom", 66, 19, "vehicle", 7, True, False, (1, 2, 3))
    custom_id2label = dict(createPanopticImgs.id2label)
    custom_id2label[66] = custom_label
    monkeypatch.setattr(createPanopticImgs, "id2label", custom_id2label)

    synthetic_instance_img = Image.fromarray(
        np.array([[0, segment_id], [segment_id, 0]], dtype=np.int32), mode="I"
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    with monkeypatch.context() as m:
        m.setattr(
            createPanopticImgs.Image, "open", lambda _path: synthetic_instance_img
        )
        m.setattr(createPanopticImgs.np, "unique", lambda _arr: [0, segment_id])
        createPanopticImgs.convert2panoptic(
            cityscapesPath=str(tmp_path / "gtFine"),
            outputFolder=str(out_dir),
            useTrainId=False,
            setNames=["val"],
        )

    panoptic_png = (
        out_dir
        / "cityscapes_panoptic_val"
        / "testcity_000000_000019_gtFine_panoptic.png"
    )
    pan_rgb = np.array(Image.open(panoptic_png))
    decoded = rgb2id(pan_rgb)

    assert decoded[0, 1] == segment_id
    assert decoded[1, 0] == segment_id
    assert decoded[0, 0] == 0

    with open(out_dir / "cityscapes_panoptic_val.json", "r") as f:
        data = json.load(f)
    assert data["annotations"][0]["segments_info"][0]["id"] == segment_id


def test_convert2panoptic_encodes_standard_stuff_and_thing_segments(tmp_path):
    gt_dir = tmp_path / "gtFine" / "val" / "testcity"
    gt_dir.mkdir(parents=True)
    inst_png = gt_dir / "testcity_000000_000019_gtFine_instanceIds.png"
    arr = np.array([[7, 26000], [26001, 0]], dtype=np.uint16)
    Image.fromarray(arr).save(inst_png)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    createPanopticImgs.convert2panoptic(
        cityscapesPath=str(tmp_path / "gtFine"),
        outputFolder=str(out_dir),
        useTrainId=False,
        setNames=["val"],
    )

    panoptic_png = (
        out_dir
        / "cityscapes_panoptic_val"
        / "testcity_000000_000019_gtFine_panoptic.png"
    )
    decoded = rgb2id(np.array(Image.open(panoptic_png)))
    assert decoded[0, 0] == 7
    assert decoded[0, 1] == 26000
    assert decoded[1, 0] == 26001
    assert decoded[1, 1] == 0
