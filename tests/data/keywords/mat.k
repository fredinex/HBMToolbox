*KEYWORD
*PARAMETER
Iact              50
*MAT_DAMPER_VISCOUS
         1      50.0
$
*MAT_024
         2  7.85e-09  210000.0       0.3     250.0
       0.0       0.0
       0.0      0.02      0.05       0.1
     250.0     280.0     320.0     360.0
$
*MAT_PLASTIC_KINEMATIC
         3  7.85e-09  210000.0       0.3     250.0    1000.0       0.0
       0.0       0.0       0.0       0.0
$
*MAT_KELVIN-MAXWELL_VISCOELASTIC
         4     1e-09    2200.0      10.0       1.0      0.05
$
*MAT_RIGID
         5  7.85e-09  210000.0       0.3                              an
       1.0         7         7
         0       0.0       0.0       0.0       0.0       0.0
$
*MAT_FU_CHANG_FOAM
         6     2e-10      50.0       0.0       0.0       0.0       0.0       0.0
       0.0       0.0       0.0       0.0         0       0.0       0.0       0.0
       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0
       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0
$
*MAT_PLASTICITY_COMPRESSION_TENSION
         7  7.85e-09  210000.0       0.3       0.0       0.0       0.0       0.0
         0         0         0         0         0         0         0         0
         0         0         0         0         0                             0
         0
$
*MAT_SPRING_MUSCLE
         8       1.0     100.0       0.0     -&act     500.0       0.0       0.0
       0.0       1.5       0.0
$
*MAT_ELASTIC_FLUID
         9     1e-09    2200.0
      0.01       0.0
$
*MAT_ELASTIC_TITLE
rubber pad
        10     1e-09      10.0      0.49
*MAT_ADD_EROSION
        10       0.0       0.0       0.0       0.0       0.0       1.0       1.0
      -0.5       0.0     350.0       0.0       0.0       0.0       0.0       0.0
$
*MAT_SPRING_ELASTIC
        11     100.0
$
*MAT_SPRING_GENERAL_NONLINEAR_TITLE
nonlinear spring
        12        10        11       0.0       1.0      -1.0
$
*MAT_NONLINEAR_PLASTIC_DISCRETE_BEAM
        13     1e-09       0.0       0.0       0.0       0.0       0.0       0.0
       0.0       0.0       0.0       0.0       0.0       0.0         0
         0         0         0         0         0         0
       0.0       0.0       0.0       0.0       0.0       0.0
       0.0       0.0       0.0       0.0       0.0       0.0
       0.0       0.0       0.0       0.0       0.0       0.0
$
*MAT_LOW_DENSITY_FOAM_TITLE
seat foam
        14   3.2e-11      10.0        20       0.0       0.0       0.0       0.1
       0.0       0.0       0.0       0.0       0.0       0.0       0.0
$
*MAT_MODIFIED_PIECEWISE_LINEAR_PLASTICITY_TITLE
modified plasticity
        15  7.85e-09  210000.0       0.3     300.0       0.0       0.1       0.0
       0.0       0.0         0         0       0.0       0.5       0.3         4
       0.0       0.1       0.2       0.0       0.0       0.0       0.0       0.0
     300.0     350.0     400.0       0.0       0.0       0.0       0.0       0.0
$
*MAT_SPRING_NONLINEAR_ELASTIC
        16        20        21
$
*MAT_SEATBELT_TITLE
belt with bending
        17     0.001        10        11       0.0       0.0       0.1    1000.0
       1.0       2.0       4.0       1.0    1020.0    1020.0      0.05
$
*MAT_SPOTWELD
        18  7.85e-09  210000.0       0.3     300.0       0.0       0.0       0.0
       0.1       0.0       0.0       0.0       0.0       0.0       0.0         0
$
*MAT_NONLINEAR_ELASTIC_DISCRETE_BEAM
        19     1e-09        10        11        12         0         0         0
        13        14        15         0         0         0
       0.0       0.0       0.0       0.0       0.0       0.0
     100.0     100.0     100.0      50.0      50.0      50.0
       1.0       1.0       1.0       0.5       0.5       0.5
$
*EOS_GRUNEISEN
         1    0.4569      1.49       0.0       0.0      2.17       0.0       0.0
       1.0                   0
*END
