#!/bin/sh
# The eflp-dd runs for the lines of data/allsols1500_extended.txt that ef does
# not certify without GRH. Run from this directory after make. Each command
# prints "line=..., N=..., r=..., res=..."; the line is certified if res > 0.
# -f 16 runs ftable with 16 threads; -t gives the time limit for the simplex
# solver in minutes (default 120).

# generic surfaces with N < 657
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 76 9000 # N = 461
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 79 30000 # N = 464
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 80 50000 # N = 472
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 101 21000 # N = 523
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 114 32000 # N = 550
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 118 12000 # N = 555
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 122 9000 # N = 561
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 129 18000 # N = 574
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 136 40000 # N = 587
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 142 16000 # N = 597
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 154 39000 # N = 623
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 166 24000 # N = 633

# reducible L-functions
./eflp-dd -t 10 -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 271 8000 # N = 784
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 514 13000 # N = 1064
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 530 10000 # N = 1080
./eflp-dd -t 10 -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 542 8000 # N = 1089
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 595 12000 # N = 1139
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 600 8500 # N = 1140
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 643 10000 # N = 1176
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 653 55000 # N = 1188
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 657 12000 # N = 1190
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 689 9500 # N = 1218
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 724 10000 # N = 1254
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 818 14000 # N = 1320
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 820 7000 # N = 1323
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 822 10000 # N = 1326
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 824 9500 # N = 1326
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 858 15000 # N = 1350
./eflp-dd -t 720 -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 860 90000 # N = 1350
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 882 15000 # N = 1369
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 884 12000 # N = 1369
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 895 8500 # N = 1378
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 898 60000 # N = 1380
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 925 12000 # N = 1404
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 935 14000 # N = 1407
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 975 11000 # N = 1443
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 997 12000 # N = 1460
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 1003 10000 # N = 1463
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 1022 22000 # N = 1482
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 1027 15000 # N = 1482

# bonus generic surfaces
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 215 7000 # N = 713
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 366 10000 # N = 909
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 241 11000 # N = 743
./eflp-dd -t 45 -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 682 12000 # N = 1210
./eflp-dd -t 45 -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 1018 12000 # N = 1476
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 557 19000 # N = 1104
./eflp-dd -t 10 -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 629 18000 # N = 1164
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 475 21000 # N = 1026
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 1006 25000 # N = 1468
./eflp-dd -t 50 -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 676 24000 # N = 1206
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 293 28000 # N = 816
./eflp-dd -t 50 -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 982 30000 # N = 1445
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 675 36000 # N = 1206
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 328 36000 # N = 856
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 431 39000 # N = 976
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 516 40000 # N = 1070
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 356 39000 # N = 893
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 464 42000 # N = 1012
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 663 41000 # N = 1197
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 427 50000 # N = 971
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 452 52000 # N = 997
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 549 55000 # N = 1094
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 389 67000 # N = 932
./eflp-dd -t 720 -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 645 82000 # N = 1176
./eflp-dd -f 16 ../data/allsols1500_extended.txt ../data/all_surfaces_1500.gp 502 83000 # N = 1051
