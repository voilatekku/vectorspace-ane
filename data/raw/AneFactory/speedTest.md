Conv2d(in=2048, out=2048). Test with various seq Len and compute unit on iPhone 14

1, CPU: 0.09
1, ANE: 0.58
64, CPU: 0.21
64, ANE: 0.46
2048, CPU: 2.35
2048, ANE: 7.31
10000, CPU: 36.05
10000, ANE: 10.85
15000, CPU: 61.73
15000, ANE: 15.77
17000 does not run on ANE


Pressure Test. 15000 * 15000 * 1 * 1 Conv2d

450MB Full
seqLen: Fits
[4]:  9
[8000]: 9
RangeDim(1, 8000, default=512): 9

225MB P8
[8000]:  19
RangeDim(1, 8000, default=512): 18





Layer by Layer optimzation
Assuming in Ext


QKV Layer, S = 1

    self.q = nn.Conv2d(1024, 2048, 1)
    self.k = nn.Conv2d(1024, 1024, 1)
    self.v = nn.Conv2d(1024, 1024, 1)
CPU: 0.11
NE: 0.49
Similar result with q norm and k norm

    self.q = nn.Linear(1024, 2048, 1)
    self.k = nn.Linear(1024, 1024, 1)
    self.v = nn.Linear(1024, 1024, 1)
For both FULL and P4, and L4:
CPU: 0.07
did not trigger ANE


Q*K

PREFILL: q Shape: (1, 2048, 1, S). k: (1, S, 1, 2048)
    a = torch.einsum('bchq,bkhc->bkhq', q, k).
S=2000, CPU: 7.42
S=2000, NE: 6.02
S=4000, CPU: 25.60
S=4000, NE: 27.83
S=8000, CPU: 109.23
S=8000, NE: 126.22

with scaling
    self.head_dim = 128
    self.scaling = self.head_dim**-0.5
    a = torch.einsum('bchq,bkhc->bkhq', q, k) * self.scaling
S=8000, CPU: 114.65
S=8000, NE: 126.14

EXT: q Shape: (1, 2048, 1, 1). k: (1, S, 1, 2048)
    a = torch.einsum('bchq,bkhc->bkhq', q, k) * self.scaling
S=8000, CPU: 2.67
Did not trigger NE run

PREFILL: q Shape: (1, 2048, 1, S). k: (1, S, 1, 2048)
    self.head_dim = 128
    self.scaling = self.head_dim**-0.5
    self.num_key_value_groups = 2
    self.num_key_value_heads = 8
    mh_q = q.split(self.head_dim, dim=1)
    mh_k = k.split(self.head_dim, dim=3)
    attn_weights = []
    for i in range(self.num_key_value_heads):
        for j in range(self.num_key_value_groups):
            index = i * self.num_key_value_groups + j
            single_head_weight = torch.einsum('bchq,bkhc->bkhq', mh_q[index], mh_k[i]) # * self.scaling
            attn_weights.append(single_head_weight)
    return attn_weights
S=4000, CPU: Very large
S=4000, NE: 12.48
S=8000, NE report says run of of memory


EXT: q Shape: (1, 2048, 1, 1). k: (1, S, 1, 2048)
    self.head_dim = 128
    self.scaling = self.head_dim**-0.5
    self.num_key_value_groups = 2
    self.num_key_value_heads = 8
    mh_q = q.split(self.head_dim, dim=1)
    mh_k = k.split(self.head_dim, dim=3)
    attn_weights = []
    for i in range(self.num_key_value_heads):
        for j in range(self.num_key_value_groups):
            index = i * self.num_key_value_groups + j
            single_head_weight = torch.einsum('bchq,bkhc->bkhq', mh_q[index], mh_k[i]) # * self.scaling
            attn_weights.append(single_head_weight)
    return attn_weights
S=8000, CPU: 4.65
Did not trigger NE run

Ext: q Shape: (1, 1, HIDDEN_SIZE). k: (1, HIDDEN_SIZE, SEQLEN)
    a = torch.matmul(q, k) * self.scaling
S=4000, CPU: 0.44
S=8000, CPU: 1.03
Did not trigger NE

Prefill: q Shape: (1, SEQLEN, HIDDEN_SIZE). k: (1, HIDDEN_SIZE, SEQLEN)
    a = torch.matmul(q, k) * self.scaling
S=4000, NE: 37.53
S=4000, CPU: 116.57
S=4000, GPU: 195.38


Ext: q Shape: (1, 1, HIDDEN_SIZE). k: (1, SEQLEN, HIDDEN_SIZE)
    k = torch.transpose(k, 1, 2)
    a = torch.matmul(q, k) * self.scaling
S=4000, CPU: 0.7
S=4000, CPU: 2.04
Does not trigger NE

Ext with State: q Shape: (1, 1, HIDDEN_SIZE). k: (1, 1, HIDDEN_SIZE)
    keyCache = torch.zeros(1, HIDDEN_SIZE, SEQLEN)
    self.register_buffer("keyCache", keyCache)
    k = torch.transpose(k, 1, 2)
    key = self.keyCache
    key[:, :, 100:101] = k
    a = torch.matmul(q, key) * self.scaling
Suprisingly, appears to be working when S the below value, but not any other S
S=8000, NE: 1.43
S=8000, CPU: 1.08
S=12000, NE: 2.00
S=12000, CPU: 1.93
S=16000, CPU: 2.44
S=16000, NE: 2.07

Same as above, with rest of attention until o_proj
    value = self.valueCache
    value[:, 100:101, :] = v
    a = nn.functional.softmax(a, dim=-1)
    a = a + mask
    a = torch.matmul(a, value)
S=64, NE: Did not trigger
S<101 gives compilation error
S=128, CPU: 0.07
S=8000, NE: 2.1
S=8000, CPU: 3.04
S=16000, NE: 3.34
S=16000, CPU: 5.98

Full Attention from QKV proj to the rest without with o proj
S=128, CPU: 0.16
S=128, App CPU: 0.96

As above, with O proj
    self.o = nn.Linear(2048, 1024, 1)
S=128, CPU: 0.16
S=128, NE: 0.58


Qwen3NEMLP (this one is with Conv2d)
FULL
S=1, CPU: 0.40
S=1, NE: 0.76
S=64, CPU: 0.53
S=64, NE: 0.72
S=128, CPU: 0.94
S=128, NE: 0.73
S=512, CPU: 3.37
S=512, NE: 1.73
S=2000, CPU: 14.08
S=2000, NE: 5.21
S=8000, CPU: 110.11
S=8000, NE: 20.11
P4
S=1, CPU: 0.95
S=1, NE: 0.55


modeling_qwen3.Qwen3MLP (with Linear)
FULL
S=1, CPU: 0.33
S=1, NE: 0.71
S=64, CPU: 1.08
S=64, NE: 0.76
S=8000, CPU: 85.68
S=8000, NE: 19.04
P4
S=1, CPU: 0.34
S=1, NE: 0.35

MLP with o_proj first, SeqLen = 1
NE: 0.39
CPU: 0.50
App NE: 2.18

1.Attn without O proj CPU; 2.MLP with o proj
App, MLP NE: 1.37
App, NLP CPU: 0.95

Above 1, 2 in a single module:
CPU: 0.77
NE: 1.03
App, CPU: 0.85
App, NE: 1.5

Above with 28 layers
CPU: 22.41
NE: 18.91
GPU: 23.29
App、NE: 18.35
NE, P4: 5.74
App, NE, P4: 5.77

apply rot test. One full decoder layer set up 
Without additional stuff: 
NE 1.28
With
    k = k.reshape(1, 1, 8, 128)
    k = k * cos
    k = k.reshape(1, 1, 1024)
NE: 1.28

rot Emb test
Conv2d: 8.83

Single layer on mac quant test
Seq 127
Ext, p2: 0.35
Ext, p3: 0.36
Ext, p4: 0.35
Ext, p6: 0.40
Ext, p8: 0.49
Ext, full: 0.76

Full 28 layers with head quant test

SEQ 127
Prefill, P4: 23.8
Prefill, P4, App: 25.00
Prefill, P6, App: 26.09
Ext, p6, app: 7.65



context length test
ContextSize, timeToSecondToken, t/s
127, 0.09, 127
1024, 3.05, 69
2048, 16.8, 38.2
4000, 28, 20
(mac single layer without head)
127 0.43
1024 0.76
2048 1.27
4000 1.91
8000 3.5


Memoery test
300MB 0.6 ext p4
SeqLen, enumN, memoryN, compileTime(single layer without head), run time(single layer without head)
4000, 1, 13, 496
4000, 2, 11, 629
4000, 3, 11, 1042
4000, 4, , 1113
4000, 5, , 1474
4000, 5, , 1577
4000, 6, 11, 1852


modelSize=229,867,520 : wiredMemory=242,155,776 : 