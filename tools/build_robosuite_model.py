"""Generate robosuite assets from the working SO-101 XML; never write the source."""

from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models/so101_4dof.xml"
DEST = ROOT / "models/so101"


def flatten_defaults(root):
    """Resolve MJCF default inheritance, including childclass, before splitting."""
    classes = {"main": {}}

    def collect(node, parent):
        values = deepcopy(parent)
        for child in node:
            if child.tag != "default":
                values.setdefault(child.tag, {}).update(child.attrib)
        classes[node.get("class", "main")] = values
        for child in node.findall("default"):
            collect(child, values)

    for node in root.findall("default"):
        collect(node, classes["main"])
    for node in list(root.findall("default")):
        root.remove(node)

    def resolve(node, inherited="main"):
        active = node.attrib.pop("class", inherited)
        for key, value in classes[active].get(node.tag, {}).items():
            node.attrib.setdefault(key, value)
        inherited = node.attrib.pop("childclass", inherited)
        for child in node:
            resolve(child, inherited)

    resolve(root)


def write_xml(root, name):
    ET.indent(root, space="  ")
    path = DEST / name
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    print(path.relative_to(ROOT))


def build():
    root = ET.parse(SOURCE).getroot()
    flatten_defaults(root)
    root.set("model", "so101_4dof_robosuite")
    # robosuite resolves asset paths relative to XML, ignoring compiler meshdir.
    root.find("compiler").attrib.pop("meshdir", None)
    for mesh in root.findall("asset/mesh"):
        mesh.set("name", mesh.get("name", Path(mesh.get("file")).stem))
        mesh.set("file", "../assets/" + mesh.get("file"))
    for index, geom in enumerate(root.findall(".//geom")):
        geom.set("name", f"so101_geom_{index}")
        # robosuite uses 0 = collision and 1 = visual.
        geom.set("group", {"2": "1", "3": "0"}.get(geom.get("group"), "0"))
    for site in root.findall(".//site"):
        site.set("size", "0.003")
        site.set("rgba", "0 0 0 0")
    ET.SubElement(root.find("worldbody/body"), "site", name="right_center",
                  pos="0 0 0", size="0.003", rgba="0 0 0 0")
    DEST.mkdir(exist_ok=True)
    write_xml(deepcopy(root), "so101_4dof_robosuite.xml")

    # Split only at the existing fixed wrist-to-gripper connection. The mount
    # keeps the source transform and the gripper's eef body is identity there.
    wrist = root.find(".//body[@name='wrist']")
    jaw_base = wrist.find("body[@name='gripper']")
    mount = ET.Element("body", name="right_hand",
                       pos=jaw_base.get("pos"), quat=jaw_base.get("quat"))
    wrist.remove(jaw_base)
    wrist.append(mount)
    jaw_base.set("name", "eef")
    jaw_base.set("pos", "0 0 0")
    jaw_base.set("quat", "1 0 0 0")
    gripper = ET.Element("mujoco", model="so101_integrated_gripper")
    gripper.append(deepcopy(root.find("compiler")))
    gripper.append(deepcopy(root.find("asset")))
    ET.SubElement(gripper, "worldbody").append(jaw_base)
    actuator = root.find("actuator")
    jaw_actuator = actuator.find("position[@name='gripper']")
    actuator.remove(jaw_actuator)
    ET.SubElement(gripper, "actuator").append(jaw_actuator)
    sensors = ET.SubElement(gripper, "sensor")
    ET.SubElement(sensors, "force", name="force_ee", site="gripperframe")
    ET.SubElement(sensors, "torque", name="torque_ee", site="gripperframe")
    write_xml(root, "robot.xml")
    write_xml(gripper, "gripper.xml")


if __name__ == "__main__":
    build()
