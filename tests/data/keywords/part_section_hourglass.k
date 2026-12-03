*KEYWORD
*SECTION_DISCRETE
         9         0       0.0
       0.0       0.0
*SECTION_SHELL_TITLE
shell section 2
         2         2       1.0         3
       1.5       1.5       1.5       1.5
shell section 3
         3         2       1.0         5
       2.0       2.0       2.0       2.0
shell section 4
         4         9       1.0         0       1.0       0.0         1         0
       3.0       3.0       3.0       3.0
       0.0      90.0
shell section 5
         5         9       1.0         0       1.0       0.0         1         0
       3.0       3.0       3.0       3.0
       0.0      90.0
*SECTION_SOLID
         1         1
*HOURGLASS
         4         4       0.1
*PART
$PR_PART_COL 1 78045570
my shell part
         1         2         3
*PART_CONTACT
$PR_PART_COL 5 78045570
contact part
         5         2         3
       0.2       0.2
*PART_INERTIA
local rigid body
        10         2         3         0         0         0         0         0
       0.0       0.0       0.0       1.0         1       999
       3.0       0.0       0.0       2.0       0.0       1.0
       0.0       0.0       0.0       0.0       0.0       0.0
       0.0       0.0       0.0       0.0       0.0       0.0        99
*PART_PRINT
printed part
        11         2         3         0         0         0         0         0
         1
*END
