# Kriging contact example

A minimal model for `scripts/interpolateByKriging.py --enforceContacts`: a kriged
block that a target posture drives straight into a contact partner.

```
 z=4  +-----------+   driver skin (part 3) -- shells sharing the flesh block's
 z=3  +-----------+   top face and the top layer of its four sides. Those shared
      |           |   nodes are the interface, i.e. the kriging control points.
 z=2  |  flesh    |   part 1, the kriged block (3 hex layers); its lower half
 z=1  +-----------+   carries no control point and is free to be pushed around
                        (gap)
 z=0  +===========+   bone (part 2), the contact master, wider in x/y
 z=-1 +===========+
```

`*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE`, slave part 1, master part 2 (both by part
id). `target.k` is the same mesh with the flesh block and its skin translated down
by 2.5 and the bone lifted by 0.5:

| | flesh block z | bone top z |
|---|---|---|
| `model.k` | 1.0 … 4.0 | 0.0 |
| `target.k` | −1.5 … 1.5 | 0.5 |

So the target itself is *penetrating*: the block's underside lands a full unit inside
the bone, while the driver skin (0.5 … 1.5) stays clear of it. That is what
`--enforceContacts` has to resolve.

Regenerate the two decks with `python make_model.py [OUTDIR]`.

## Running it

Without enforcement the block simply follows the target, straight through the bone:

```console
$ python scripts/interpolateByKriging.py \
    -m examples/kriging_contact/model.k -p 1 \
    -t examples/kriging_contact/target.k -o /tmp/morphed_free.k
```
→ the block's underside sits at z = −1.5, a full unit inside the bone.

With enforcement it compresses and rests on the bone:

```console
$ python scripts/interpolateByKriging.py \
    -m examples/kriging_contact/model.k -p 1 \
    -t examples/kriging_contact/target.k \
    --enforceContacts --substeps 10 -o /tmp/morphed_contact.k
```
→ the underside sits at z = 0.5, exactly on the bone's target top face, and the
block has compressed to reach it. `--contactOffset 0.2` keeps a gap instead (z = 0.7).

Check it with:

```python
from HBMToolbox.DynaParser import read
model, out = read("examples/kriging_contact/model.k"), read("/tmp/morphed_contact.k")
bottom = [n for n in model.graph.part_mesh([1])[1]
          if abs(model.graph.node_coordinates(n)[2] - 1.0) < 1e-9]
print(min(out.graph.node_coordinates(n)[2] for n in bottom))
```

The example is deliberately built so that it exercises the two things that made
enforcement a no-op or worse:

* **the master moves too.** The bone is lifted in the target, so enforcing against
  its *initial* position would leave the block 0.5 too low. The script therefore
  applies the target to the surrounding structure before kriging, not after.
* **most slaves are also control points.** The whole flesh block is the contact
  slave, but its skin nodes are the interface anchors. Projecting one of those back
  onto the master would add a second, contradictory control point at the same
  position and make the dual-kriging system singular; they are skipped instead
  (`N slave node(s) skipped: their motion is prescribed by a control point`).
