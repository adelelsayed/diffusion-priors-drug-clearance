"""Split a course tensor file into two contiguous halves (courses are stored sorted by patient id, so the halves are
patient-disjoint except possibly one patient at the boundary). Used for cross-fitted physics features (M4+phys).

    python experiments/split_half.py <train.pt> <outA.pt> <outB.pt>
Prints only the two course counts.
"""
import sys

import torch

src, oa, ob = sys.argv[1:4]
d = torch.load(src, weights_only=False)
N = len(d["end"])
h = N // 2


def sub(sl):
    return {k: (v[sl] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == N else v) for k, v in d.items()}


torch.save(sub(slice(0, h)), oa)
torch.save(sub(slice(h, N)), ob)
print(f"half A: {h} courses, half B: {N - h} courses")
