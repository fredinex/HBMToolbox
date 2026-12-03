# Ligament clearance example

A minimal model for `ClearanceProjector` (and for
`scripts/interpolateByKriging.py --obstacleParts`): a ligament strand left running
straight through the bone it should pass over, as a kriging morph leaves it.

```
 z=1.2                  ____                 bone (part 2), domed over mid-span and
                     _--    --_              flat (z=0) at both ends, so the
 z=0.4  ############################         insertions rest *on* it
 z=0.0  #########|################|##   <-   ligament (part 1), one hex layer,
        ------__              __------       z = 0 .. 0.4, x = 0 .. 10
 z=-6.0 ############################
        ^                          ^
        insertion pads (parts 3, 4) share the ligament's end nodes
```

The pads are what make the end nodes the **interface** — used by the ligament *and*
by another part — which is the same rule a kriging morph uses to pick its control
points, and how the projector finds the insertions without being told.

| | ligament underside at mid-span | bone top there |
|---|---|---|
| `model.k` | 0.0 | 1.2 |
| after correction | 1.5 | 1.2 |

Regenerate the deck with `python make_model.py [OUTDIR]`.

## Running it

```console
$ python -c "
from HBMToolbox.DynaParser import read
from HBMToolbox.Tools import ClearanceProjector
deck = read('examples/ligament_clearance/model.k')
print(ClearanceProjector(deck)
      .addParts([1]).addObstacleParts([2])
      .setClearance(0.3).setAttachment(transition=2.0)
      .run().summary())
deck.write('/tmp/cleared.k')"
clearance: 1 pass(es), 102 violating node(s), 114 moved -- converged, ...
```

Or as the last step of a morph, which is how it is meant to be used — the kriging
places the insertions, the clearance pass fixes what the field could not know about:

```console
$ python scripts/interpolateByKriging.py \
    -m examples/ligament_clearance/model.k -p 1 \
    -t TARGET.k --obstacleParts 2 --clearance 0.3 \
    --attachmentTransition 2.0 -o cleared.k
```

If the model is in millimetres, `--clearance 1.0` asks for a 1 mm gap; the number is
always in the model's own length units.

## What the example is built to show

* **The middle has to lift.** Between x=1 and x=9 the bone rises to z=1.2 while the
  slab sits at z=0…0.4, so most of the strand starts *inside* the bone. Afterwards
  its underside sits at 1.5 — the bone's 1.2 plus the 0.3 clearance.

* **The insertion must not.** At x=0 and x=10 the bone's top is exactly z=0 and the
  ligament rests on it, as an insertion should. Demanding clearance there would peel
  the ligament off the bone it attaches to. Run it without `--attachmentTransition`
  and the row beside the insertion lifts the full 0.3; with a transition of 2.0 it
  lifts 0.18, and the insertion nodes themselves never move at all.

* **The slab must stay a slab.** Both faces of the ligament are inside the bone and
  both are measured to the same surface, so correcting each node to *exactly* its
  clearance would send them to the same place — a strand of zero thickness. The
  correction is an inequality instead, and the relaxation carries the slab out
  together. Compare `.setRelaxation(0)`, which reproduces the collapse.

Check the result with:

```python
from HBMToolbox.DynaParser import read
from HBMToolbox.Tools import MeshQuality
from examples.ligament_clearance.make_model import bone_top

out = read("/tmp/cleared.k")
mid = 1000 + 21 + 10                       # underside, mid-span
z = out.graph.node_coordinates(mid)
print(z[2] - bone_top(z[0]))               # -> 0.3
print(MeshQuality(out, parts=[1]).run().summary())
```
