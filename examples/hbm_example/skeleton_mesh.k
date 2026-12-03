*KEYWORD
$
$
*ELEMENT_SOLID
       1     300       1       2       5       4       7       8      11      10
       2     300       2       3       6       5       8       9      12      11
$
*ELEMENT_SHELL
      11     100       7       8      11      10
      12     100       8       9      12      11
      13     200       1       2       5       4
      14     200       2       3       6       5
$
*DEFINE_COORDINATE_NODES_TITLE
my cosys
         1      1004      1006      1010                   X
$
*SET_SHELL_LIST
       210
        11        12        13        14
$
*SET_SOLID_LIST
       200
         1         2
$
*END
