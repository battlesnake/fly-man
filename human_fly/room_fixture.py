"""A shared-geometry room for RGB calibration, independent of the walking task."""

from xml.etree.ElementTree import Element, SubElement, tostring

import mujoco
import numpy as np


COLOURS = {
    "wall": (.59, .62, .64, 1), "stripe": (.55, .58, .60, 1),
    "floor": (.36, .39, .37, 1), "frame": (.35, .38, .40, 1),
    "glass": (.71, .84, .88, .12), "outside": (.75, .88, .91, 1),
    "swatter": (.76, .25, .35, 1), "poster": (.73, .28, .37, 1),
}


def room_xml():
    root = Element("mujoco", model="human-fly-room-calibration")
    SubElement(root, "option", gravity="0 0 -9.81", timestep="0.002")
    visual = SubElement(root, "visual")
    SubElement(visual, "global", offwidth="512", offheight="512")
    SubElement(visual, "quality", shadowsize="512", offsamples="0")
    SubElement(visual, "headlight", ambient=".45 .45 .45", diffuse=".5 .5 .5", specular="0 0 0")
    world = SubElement(root, "worldbody")
    SubElement(world, "light", pos="0 0 5", dir="0 0 -1", diffuse=".5 .5 .5")
    for name, roll in (("forward", 0.), ("tilted", .15)):
        c, s = np.cos(roll), np.sin(roll)
        SubElement(world, "camera", name=name, pos="0 -3 1.6", fovy="70",
                   xyaxes=f"{c} 0 {s} {-s} 0 {c}")

    def box(name, position, size, category, collision=True, parent=world):
        return SubElement(parent, "geom", name=name, type="box",
                          pos=" ".join(map(str, position)), size=" ".join(map(str, size)),
                          rgba=" ".join(map(str, COLOURS[category])),
                          contype="1" if collision else "0", conaffinity="1" if collision else "0")

    box("floor", (0, 0, -.1), (5, 5, .1), "floor")
    box("wall_west", (-4.1, 0, 1.5), (.1, 4.1, 1.5), "wall")
    box("wall_east", (4.1, 0, 1.5), (.1, 4.1, 1.5), "wall")
    box("wall_south", (0, -4.1, 1.5), (4.2, .1, 1.5), "wall")
    # North wall has an open door, a glazed door, and a raised glazed window.
    intervals = [(-4., -2.75), (-1.45, -.65), (.65, 1.5), (2.7, 4.)]
    for i, (left, right) in enumerate(intervals):
        box(f"wall_pier_{i}", ((left + right) / 2, 4.1, 1.5), ((right - left) / 2, .1, 1.5), "wall")
    box("wall_lintel", (0, 4.1, 2.65), (4, .1, .35), "wall")
    box("wall_window_sill", (2.1, 4.1, .45), (.6, .1, .45), "wall")
    box("glass_door", (0, 4.05, 1.15), (.65, .025, 1.15), "glass")
    box("glass_window", (2.1, 4.05, 1.6), (.6, .025, .7), "glass")
    for i, x in enumerate((-2.75, -1.45, -.65, .65, 1.5, 2.7)):
        box(f"frame_{i}", (x, 3.97, 1.15), (.035, .04, 1.15), "frame")
    for i, height in enumerate((.6, 1.05, 1.55, 2.15, 2.65)):
        for j, (left, right) in enumerate(intervals if height < 2.3 else [(-4, 4)]):
            box(f"stripe_n_{i}_{j}", ((left + right) / 2, 3.997, height), ((right - left) / 2, .002, .02), "stripe", False)
        for side in (-1, 1):
            box(f"stripe_side_{i}_{side}", (side * 3.997, 0, height), (.002, 4, .02), "stripe", False)
    box("outside", (0, 5, 1.8), (8, .02, 4), "outside", False)
    swatter = SubElement(world, "body", name="swatter", pos="-1.05 1.2 1.65", mocap="true")
    box("swatter_head", (0, 0, 0), (.18, .025, .22), "swatter", True, swatter)
    box("swatter_handle", (0, 0, -.4), (.025, .025, .2), "swatter", True, swatter)
    poster = SubElement(world, "body", name="poster", pos="1.05 2.8 1.65", mocap="true")
    box("poster", (0, 0, 0), (.25, .025, .32), "poster", True, poster)
    probe = SubElement(world, "body", name="probe", pos="0 0 -5")
    SubElement(probe, "freejoint")
    SubElement(probe, "geom", name="probe", type="sphere", size=".12", mass="1", rgba="0 0 0 0")
    return tostring(root, encoding="unicode")


def set_appearance(model, semantic=True):
    """Change only surface appearance; keep collision and occlusion geometry."""
    for i in range(model.ngeom):
        name = model.geom(i).name
        if name == "probe":
            continue
        category = next((key for key in COLOURS if name.startswith(key)), None)
        if category is None:
            raise ValueError(name)
        rgba = np.asarray(COLOURS[category]).copy()
        if not semantic:
            if category == "wall": rgba[:3] = (.76, .71, .63)
            elif category == "stripe": rgba[:3] = (.72, .67, .59)
            elif category == "floor": rgba[:3] = (.48, .32, .21)
            elif category == "frame": rgba[:3] = (.33, .25, .18)
            elif category == "swatter": rgba[:3] = (.84, .20, .27)
            elif category == "poster": rgba[:3] = (.55, .34, .63)
        model.geom_rgba[i] = rgba


def contact_checks(model, data):
    probe = model.geom("probe").id
    results = {}
    for name, xyz in (("open_door", (-2.1, 4.05, 1.2)), ("glass_door", (0, 4.05, 1.2)),
                      ("glass_window", (2.1, 4.05, 1.6)), ("solid_wall", (-3.5, 4.05, 1.2))):
        data.qpos[:3] = xyz
        mujoco.mj_forward(model, data)
        touched = [model.geom(c.geom2 if c.geom1 == probe else c.geom1).name
                   for c in data.contact if probe in (c.geom1, c.geom2)]
        if bool(touched) != (name != "open_door"):
            raise AssertionError((name, touched))
        results[name] = touched
    data.qpos[:3] = (0, 0, -5)
    mujoco.mj_forward(model, data)
    return results
