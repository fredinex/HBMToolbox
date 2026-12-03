# Positioning example

Re-posing a model by articulating the `*ASSEMBLY` bodies of its PRIMER tree file:
`python position_example.py -m model.k`.

## The model

This example needs a deck that carries a **tree file** — the block PRIMER writes
after `*END`, framed by `*DUMMY_START` … `*DUMMY_END`, saying which parts make up
each rigid body and how each body is hinged to its parent:

```
*END
*DUMMY_START
         1THUMS AM50
*H_POINT
       0.0       0.0       0.0
*ASSEMBLY
         1Pelvis
         1         0         2                        <- 1 part set, 2 children
        21                                            <- *SET_PART 21
         2         9     20589       123              <- child 2, about node 20589
         3        16      2252       123              <- child 3, about node 2252
*ASSEMBLY
         2Lumbar spine
...
*DUMMY_END
```

Put that deck here as `model.k` (the default the script looks for), or point `-m`
at it anywhere. A model **without** a tree cannot be positioned at all — the
script says so and stops, because there is nothing that says what the rigid bodies
are. Building one for a model that has none is a tree editor's job (PRIMER
writes one).

## What it shows

Four steps, printed as it goes:

1. **The tree.** The assemblies as a hierarchy, how each is hinged, how many nodes
   each carries — and, at the end, how many nodes belong to **no** assembly. That
   last number is the one that says whether a tree is finished: flesh between the
   bodies is *meant* to be left to the blend, but a bone in no assembly is a tree
   still being written.
2. **Posing it forwards.** `--bend 12:X:25` turns assembly 12 about its local X by
   25° and writes the result out. No solve is involved, which makes it the fastest
   way to find out what a hinge you have just written down actually does — and
   whether its pivot node and axis are the ones you meant.
3. **Solving it backwards.** Give a node a target coordinate (`-t NODE,X,Y,Z`) and
   the solver finds the joint angles that get it there. With no target of its own,
   the script invents one with a known answer: it bends a joint by `--demo-angle`,
   notes where that would put a node, puts the model back, and asks the solver to
   find its own way there.
4. **The report.** What arrived, what did not, which joints are against a stop
   angle, and what was not carried.

## Reading the answer

The solved angles will usually **not** be the ones used to invent the target, and
that is correct. A body has far more freedom than a handful of targets can pin
down, so the solver returns the *least* articulation that meets them — spread over
several joints rather than all on one. A positioning run is judged on the miss at
its reference nodes, not on the angles it chose to get there.

Two flags worth reaching for:

- `--lock-root` keeps the whole dummy where it is and articulates only. Use it
  when the model must not drift — a seated occupant whose H-point is fixed.
- `--no-blend` moves only the nodes the assemblies carry. The mesh comes back torn
  open at every hinge, which is exactly why the blend exists; it is a useful way
  to *see* the articulation on its own.

For the command-line front end over the same thing (no narration, exits non-zero
when a reference node misses, so it can gate a pipeline), see
`scripts/positionModel.py`. The chapter behind both is *Positioning off the PRIMER
tree* in the Tools guide.
