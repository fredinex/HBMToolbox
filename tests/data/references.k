$ Keyword families that hold node / part / set / curve references but appear in
$ no other corpus deck. Kept minimal and syntactically valid: the point is that
$ every id-reference declaration in model/ids.py is exercised against a real
$ parsed keyword, so a declaration that has drifted from its class is caught.
*KEYWORD
*DEFINE_TRANSFORMATION
         3
    TRANSL      10.0       0.0       0.0
*DATABASE_HISTORY_NODE_ID
         1 a node
*DATABASE_HISTORY_SHELL_SET
         9
*DATABASE_HISTORY_SOLID_SET
         9
*NODE
       1             0.0             0.0             0.0
       2             1.0             0.0             0.0
*NODE_THICKNESS
         1       1.5
*NODE_TRANSFORM
         3         9
*ELEMENT_MASS_PART
       5             1.0             0.0               7
*DEFINE_COORDINATE_NODES
         2         1         2         1
*DEFINE_COORDINATE_SYSTEM
         4       0.0       0.0       0.0       1.0       0.0       0.0
       0.0       1.0       0.0
*DEFINE_TABLE
        11       1.0       0.0
*DEFINE_CURVE
         7         0       1.0       1.0       0.0       0.0
                 0.0                 0.0
*DAMPING_GLOBAL
         0       7.0       1.0
*DAMPING_PART_STIFFNESS
         5       0.1
*DEFINE_FRICTION
         1       0.1       0.1
         5         6       0.2       0.2
*CONSTRAINED_EXTRA_NODES_NODE
         5         1
*CONSTRAINED_EXTRA_NODES_SET
         5         9
*CONSTRAINED_NODAL_RIGID_BODY
         5         0         9
*CONSTRAINED_RIGID_BODIES
         5         6
*CONSTRAINED_INTERPOLATION
         1         1         7         0
*CONSTRAINED_JOINT_SPHERICAL
         1         2         0         0         0         0
*CONSTRAINED_JOINT_STIFFNESS_GENERAL
         1         5         6         0         0         1
*CONSTRAINED_SPOTWELD
         1         2
*BOUNDARY_SPC_NODE
         1         0         1         1         1         1         1         1
*BOUNDARY_SPC_SET
         9         0         1         1         1         1         1         1
*INITIAL_VELOCITY
         9         0         0         0         4

*INITIAL_VELOCITY_NODE
         1       1.0       0.0       0.0       0.0       0.0       0.0         4
*INITIAL_VELOCITY_RIGID_BODY
         5       1.0       0.0       0.0       0.0       0.0       0.0         4
*INITIAL_VELOCITY_GENERATION
         9         3       0.0       1.0       0.0       0.0

*INITIAL_FOAM_REFERENCE_GEOMETRY
       1             0.0             0.0             0.0
*LOAD_BODY_Z
         7       1.0
*LOAD_BODY_PARTS
         9
*LOAD_NODE_POINT
         1         3         7       1.0
*LOAD_NODE_SET
         9         3         7       1.0
*LOAD_RIGID_BODY
         5         3         7       1.0
*LOAD_SHELL_ELEMENT
         1         7       1.0
*CONTACT_TIED_NODES_TO_SURFACE
         9         9         4         3


*RIGIDWALL_PLANAR
         9         0         0
       0.0       0.0       0.0       1.0       0.0       0.0
*AIRBAG_REFERENCE_GEOMETRY
       1             0.0             0.0             0.0
*SENSOR_DEFINE_FORCE
         1CONTACT2           1
*END
