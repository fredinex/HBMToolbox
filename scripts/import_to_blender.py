"""Import a pyHBMToolbox glTF into Blender as real, hide-able Collections.

Blender's glTF importer turns the ``*GROUP`` hierarchy written by
``export2Blender.py`` into *parented Empty objects*, not Blender Collections --
and hiding a parent object does not hide its children, so toggling a "group" in
the outliner leaves the parts visible. This script imports the file and then
rebuilds the grouping as proper Collections: each group's parts are moved into a
named Collection, so hiding the Collection hides all of its parts.

The model transform (e.g. the mm -> m scale on the root) is baked onto each part
before the helper Empties are removed, so geometry, colours and the morph-target
deformation animation are preserved.

Run it either way:

* In Blender: open the *Scripting* tab, set ``GLTF_PATH`` below (or use the file
  picker line), and press *Run*.
* From a shell::

      blender --python scripts/import_to_blender.py -- /path/to/model.glb

Requires Blender (the ``bpy`` module); it is not importable outside Blender.
"""

from __future__ import annotations

import sys

import bpy

#: Edit this when running from Blender's Scripting tab (ignored if a path is
#: passed after ``--`` on the command line).
GLTF_PATH = "/path/to/model.glb"


def _mesh_descendants(obj) -> list:
    """Every MESH object at or below ``obj`` in the parent hierarchy."""
    out = []
    for child in obj.children:
        if child.type == "MESH":
            out.append(child)
        out.extend(_mesh_descendants(child))
    return out


def _move_to_collection(obj, collection) -> None:
    """Make ``obj`` a member of exactly ``collection``."""
    for current in list(obj.users_collection):
        current.objects.unlink(obj)
    collection.objects.link(obj)


def _bake_and_drop_empties(imported) -> None:
    """Bake each mesh's world transform, then delete the helper Empties.

    The group / model hierarchy is only there to carry the unit scale and
    grouping. Once the parts live in Collections, the Empties are clutter -- but
    the root scale must first be baked onto every mesh so nothing moves or resizes
    when the parents disappear (a keep-transform unparent).
    """
    meshes = [o for o in imported if o.type == "MESH"]
    empties = [o for o in imported if o.type == "EMPTY"]
    for mesh in meshes:
        world = mesh.matrix_world.copy()
        mesh.parent = None
        mesh.matrix_world = world
    for empty in empties:
        bpy.data.objects.remove(empty, do_unlink=True)


def import_grouped_gltf(filepath: str, *, keep_empties: bool = False) -> list:
    """Import ``filepath`` and organise its ``*GROUP`` parts into Collections.

    Returns the list of Collections created (the model collection and one per
    group). With ``keep_empties`` the parenting Empties are left in place (the
    parts are still moved into Collections, so hiding works either way).
    """
    scene = bpy.context.scene.collection

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(filepath))
    imported = [o for o in bpy.data.objects if o not in before]
    if not imported:
        print("import_to_blender: nothing was imported from", filepath)
        return []

    created: list = []
    for root in [o for o in imported if o.parent is None]:
        model_coll = bpy.data.collections.new(root.name)
        scene.children.link(model_coll)
        created.append(model_coll)

        for child in list(root.children):
            if child.type == "EMPTY":                 # a *GROUP -> its own Collection
                group_coll = bpy.data.collections.new(child.name)
                model_coll.children.link(group_coll)
                created.append(group_coll)
                for mesh in _mesh_descendants(child):
                    _move_to_collection(mesh, group_coll)
            else:                                     # a loose part -> model Collection
                _move_to_collection(child, model_coll)
                for mesh in _mesh_descendants(child):
                    _move_to_collection(mesh, model_coll)

    if not keep_empties:
        _bake_and_drop_empties(imported)

    n_parts = sum(len(c.objects) for c in created)
    print(f"import_to_blender: {len(created)} collection(s), {n_parts} part(s) from {filepath}")
    return created


def _path_from_argv() -> str | None:
    argv = sys.argv
    if "--" in argv:
        rest = argv[argv.index("--") + 1:]
        if rest:
            return rest[0]
    return None


def main() -> None:
    path = _path_from_argv() or GLTF_PATH
    if path == "/path/to/model.glb":
        raise SystemExit("set GLTF_PATH in the script, or pass a path after '--'.")
    import_grouped_gltf(path)


if __name__ == "__main__":
    main()
