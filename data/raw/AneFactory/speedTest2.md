attn mask implentations

all single layer no head

original manual without add mask and softmax
S64, 1.39
P64, 1.14
S4000, 44.13
P4000, 4.13

split to 16 (splitSIze=1) at scaledotproattention
P64, 1.64
S64, 1.38
P4000, 114.28
S4000, 4.08

splitSize=2
P64, 1.29
S64, 1.04
P4000, 117.28
S4000, 3.54

splitSize=4
P64, 1.42
S64, 1.19
P4000, 110.28
S4000, 4.08

splitSize=8
P64, 1.41
S64, 1.09
P4000, 106.28
S4000, 3


4000 splitSize=4 no head compiles on iphone
p4000 takes around 6 second on oPhone


4B, mac, PE200, 
9 layers, original. Mac: 7.59. iPhone: 10.35
9 layers with head, original. iPhone: -14
10 layers, original. iPhone: -14
12 layers, original. iPhone: -14.
12 layers, splitHeadSize=1. iPhone: -14.
18 layers, Original without softmax and mask add. Mac: 14.86. -14 on iphone

PE1000
1 layer, origianl. iPhone: 2.48
9 layers, original. iPhone: -14
9 layers, splitHeadSize=1. iPhone: 13.51

PE2000
7 layers, splitHeadSize=1. iPhone: 13.97
9 layers, splitHeadSize=1. iPhone: 17.62

PE4000, 9 layers, iPhone
splitHeadSize, unCached, P64,   E64,   P4000, E4000,     Memory Load test
1,             225k,     14.8,  11.1,  4388 , 35,        3
s1,            225k,     15.1,  17.5,  4108 , 47.26,        
2            , 170k,     13.6,  10 ,   4228 , 35.3
4            , 127k,     14.1,  10.5,  4600 , 27.7
8            , 75k ,     14.3,  10.5,  4720 , 26.6,      2
original ,     20k.  ,   13.85  10.86.      , 39.28,     >=6
options2 tested on mac, E4000 is not faster than original. Memory load test >=6.
note original has only 3 shapes which changes unCahced


splitSize compilation with single layer on iPhone



E1000 with P64
6 layers with head, original. iPhone: 14.91
9 layers with head, original. iPhone: -14
9 layers, original. iPhone: 16.2
10 layers, original. iPhone: 17.9
10 layers, splitHeadSize=1. iPhone: -14
11 layers, original. iPhone: -14


Test to find out max P length with original. 10layers
500, 11l, no
900, 10l, ok
1000, 10l, ok
1500, 10l, ok
1500, 11l, no
1500, 13l, no


E16000, 1layer, ok
E18000, 1l, no
E4000, 10l, ok
E6000, 10l, no
E8000, 10l, no
E16000, 10l, no



w8a8, 4b, 1layer, mac
full: 3.75
p2: 1.67
p4: 1.55
l8: 
l4: -14
l4a8: crash
p4a8l8: 1.65


Layer test

Layern,     P300,   E300,   P2000,  E4000
10,         95,1,   12.7    1164    42.6
6 w/H       61.7    12.2    691      (E2000)
5           45.7    6.75    572     21.9  
2           19.6    3.33    230     9.23  
1           10.4    3.84    118     5.54   


1L, E16000, original: Prediction 25.69, Load 19.07
splitSize=8, 42.78, 22.89
4, 41,74, 22.59
2, 39, 25
1, 39, 23

2L
o, 50, 28
1, 77, 29
8, 82, 27

stack, E16000
L, infer, cachedLoad
4, 96, 31
8, 191.33, 49
16 -14

27, 94
27, 93


stack
10l production: 2
10l E8000, P300: 3
9l PE200/2000: 2
9l E2000 PE300: >=4
10l PE64 E2000: >=6

10l PE200/500
stack: 3, 4 crashes after a while
o: 3
option2: 3
splitSize=8: 3, 4 crashes after a long while
splitSize=8: 1, 4 crashes after a long while

1layer load o: 26


description, wiredmemory, pressureN, mac wiredMemory
3B 1L, no mask softmax: 133,226,496, 26
..., o: 158,107,648, 30, 158,124,032
1B full: 918,644,736, 4, 918,677,504
description, mac wiredMemory
option2: 141,740,032
splitSize1: 133,472,256
s1, PE300/200: 120,758,272
s1, PE300: 120,496,128
s1: P300: 69,869,568


o: 40,669,184
no state: 41,881,600
splitSize1: 36,590,080
splitSize8: 37,785,600


stack
1l, PE64, E300: 50,692,096 ; 53,321,728
2l: 101,269,504 ; 103,899,136

1l, PE64, E16000: 50,692,096 ; 215,572,480
2l, PE64, E16000: 101,285,888 : 266,170,880

1l, PE64, E4000, E16000: 50,790,400 ; 215,654,400
19: 961,806,336 ;  1,044,264,448


group channel
per tensor: .44
1: .94
2: .60
8: .43
16: .44
32: .39
64: .40
128: .42
256: .43

cluster_dim appears not supported on ane