- **`*CONSTRAINED_NODAL_RIGID_BODY_SPC` / `_INERTIA` and `*CONSTRAINED_JOINT_..._ID` are read**,
  no longer kept verbatim: the centre-of-mass constraint card, the mass and inertia cards, and
  the joint id card (JID, heading). `Tools.constraints` places a joint stiffness at its joint
  when the deck has it.
- **Joints and joint stiffnesses are id kinds of their own.** `"joint"` is now a joint's JID
  (`*CONSTRAINED_JOINT_REVOLUTE_ID` ...), what a joint stiffness's JID and a force sensor of
  FTYPE JOINT name; `"joint_stiffness"` the JSID of a `*CONSTRAINED_JOINT_STIFFNESS`, what
  JOINTSTIF and an assembly's JSTF name. `"joint"` used to mean the stiffness, so a stiffness's
  JID was taken for a stiffness id: renumbered with the wrong ones, looked for among the
  stiffnesses. A script that renumbers `"joint"` to move stiffnesses has to say
  `"joint_stiffness"` now.
