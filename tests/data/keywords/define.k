*KEYWORD
*DEFINE_COORDINATE_SYSTEM
         1       0.0       0.0       0.0       1.0       0.0       0.0
       0.0       1.0       0.0
*DEFINE_COORDINATE_NODES
         2         1         2         3         0X
*DEFINE_COORDINATE_NODES_TITLE
cosys 2
         3         1         2         3         0X
*DEFINE_COORDINATE_NODES_TITLE
cosys 3
         4         1         2         3         0X
*DEFINE_TABLE
         9       1.0       0.0
                 0.0
                 1.0
*DEFINE_CURVE
       100
                 0.0                 1.0
*DEFINE_CURVE
       200
                 0.0                 2.0
*DEFINE_CURVE_TITLE
stress strain
         1         0       1.0       1.0
                 0.0                 0.0
                 1.0               100.0
*DEFINE_CURVE_FUNCTION
        10
sin(2.0*TIME)
*DEFINE_FRICTION
         1       0.3       0.2       0.0       0.0         0
         5         6       0.4       0.3       0.0       0.0PART      PART
         7         8       0.1       0.1       0.0       0.0PSET      PSET
*END
