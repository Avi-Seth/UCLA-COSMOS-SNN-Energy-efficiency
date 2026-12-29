"""Rebuild the seed-0 LeNet-5 from run_lenet.py, VERIFY it against the
test-set activations saved in that original run, then emit EmbedMNIST.

Run from /home/claude/embed so that /home/claude (which contains files of
unknown provenance) is NOT on sys.path.
"""
import gzip, struct, time, json, hashlib
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

# ---- identical setup to the original run --------------------------------
torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(1)

def idx(path):
    with gzip.open(path, 'rb') as f:
        magic, = struct.unpack('>I', f.read(4))
        ndim = magic & 0xFF
        dims = struct.unpack('>' + 'I'*ndim, f.read(4*ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)

D = '/home/claude/data/'
Xtr = idx(D+'train-images-idx3-ubyte.gz'); Ytr = idx(D+'train-labels-idx1-ubyte.gz')
Xte = idx(D+'t10k-images-idx3-ubyte.gz');  Yte = idx(D+'t10k-labels-idx1-ubyte.gz')

MEAN, STD = 0.1307, 0.3081
def prep(X):
    t = torch.from_numpy(X.copy()).float().div_(255.).sub_(MEAN).div_(STD)
    return t.unsqueeze(1)
Xtr_t, Xte_t = prep(Xtr), prep(Xte)
Ytr_t, Yte_t = torch.from_numpy(Ytr.copy()).long(), torch.from_numpy(Yte.copy()).long()

class LeNet5(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1   = nn.Linear(16*5*5, 120)
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, 10)
    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        self.pre  = self.fc2(x)
        self.post = F.relu(self.pre)
        return self.fc3(self.post)

net = LeNet5()
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
EPOCHS, BS = 4, 128
n = Xtr_t.shape[0]
for ep in range(EPOCHS):
    net.train(); t0 = time.time(); perm = torch.randperm(n); tot = 0.
    for i in range(0, n, BS):
        b = perm[i:i+BS]
        opt.zero_grad()
        loss = F.cross_entropy(net(Xtr_t[b]), Ytr_t[b])
        loss.backward(); opt.step()
        tot += loss.item()*len(b)
    print(f'epoch {ep+1} train_loss {tot/n:.4f} ({time.time()-t0:.0f}s)', flush=True)

# ---- extract post-ReLU fc2 activations, eval mode, original index order --
net.eval()
def embed(X, Y):
    P, correct = [], 0
    with torch.no_grad():
        for i in range(0, X.shape[0], 500):
            logits = net(X[i:i+500])
            P.append(net.post.clone())
            correct += (logits.argmax(1) == Y[i:i+500]).sum().item()
    return torch.cat(P).numpy().astype(np.float32), correct / X.shape[0]

test_X,  test_acc  = embed(Xte_t, Yte_t)
train_X, train_acc = embed(Xtr_t, Ytr_t)

# ---- VERIFICATION against the original run's saved activations ----------
ref = np.load('/home/claude/acts.npz')
ref_post, ref_acc = ref['post'], float(ref['acc'])
maxdiff = float(np.abs(test_X - ref_post).max())
identical = bool(np.array_equal(test_X, ref_post))
print('\n=== VERIFICATION vs original run ===')
print(f'test acc now {test_acc*100:.2f}%  |  original {ref_acc*100:.2f}%')
print(f'max abs difference in test activations: {maxdiff:.3e}')
print(f'bit-identical: {identical}')
if not identical:
    print('!! NOT the same model - do not claim reuse')

print(f'\ntrain acc (in-sample) {train_acc*100:.2f}%')

# ---- dead-unit accounting ----------------------------------------------
dead_te = np.where(test_X.max(0) == 0)[0]
dead_tr = np.where(train_X.max(0) == 0)[0]
dead_both = np.intersect1d(dead_te, dead_tr)
print(f'dead on test  : {len(dead_te)} units')
print(f'dead on train : {len(dead_tr)} units')
print(f'dead on both  : {len(dead_both)} -> {dead_both.tolist()}')
print(f'sparsity train: {(train_X==0).mean()*100:.2f}% zeros; '
      f'test: {(test_X==0).mean()*100:.2f}%')
print(f'active units/sample  train {(train_X>0).sum(1).mean():.1f}  '
      f'test {(test_X>0).sum(1).mean():.1f}')
print(f'value range train [{train_X.min():.3f}, {train_X.max():.3f}]  '
      f'test [{test_X.min():.3f}, {test_X.max():.3f}]')
print('label counts train', np.bincount(Ytr, minlength=10).tolist())
print('label counts test ', np.bincount(Yte, minlength=10).tolist())

# ---- save ---------------------------------------------------------------
OUT = '/mnt/user-data/outputs/'
np.savez_compressed(
    OUT + 'EmbedMNIST.npz',
    train_X=train_X, train_y=Ytr.astype(np.int64),
    test_X=test_X,   test_y=Yte.astype(np.int64))
torch.save(net.state_dict(), OUT + 'EmbedMNIST_lenet5_seed0.pt')

meta = {
  "name": "EmbedMNIST",
  "description": "84-d post-ReLU activations of LeNet-5 layer fc2 (final hidden "
                 "layer, immediately before the 10-way output layer), one vector "
                 "per MNIST image.",
  "arrays": {
    "train_X": [list(train_X.shape), "float32"],
    "train_y": [[len(Ytr)], "int64, digit 0-9"],
    "test_X":  [list(test_X.shape), "float32"],
    "test_y":  [[len(Yte)], "int64, digit 0-9"]},
  "row_order": "identical to the original MNIST idx file order; row i of "
               "train_X corresponds to training image i",
  "encoder": {
    "arch": "LeNet-5 topology (LeCun 1998) with ReLU + max-pool",
    "penultimate_layer": "fc2, Linear(120->84), activations taken AFTER ReLU",
    "training": "4 epochs, Adam lr=1e-3, batch 128, torch.manual_seed(0), "
                "torch.set_num_threads(1), no augmentation",
    "input_normalization": "x/255 then (x-0.1307)/0.3081",
    "torch_version": torch.__version__,
    "test_accuracy": round(test_acc, 4),
    "train_accuracy_in_sample": round(train_acc, 4),
    "weights_file": "EmbedMNIST_lenet5_seed0.pt"},
  "verification": {
    "bit_identical_to_original_run": identical,
    "max_abs_activation_diff": maxdiff},
  "caveats": [
    "train_X is IN-SAMPLE: the encoder was fit on these exact images, so train "
    "embeddings are more cleanly separated than test embeddings. Do not tune or "
    "evaluate a downstream model on train_X and expect test_X numbers.",
    f"{len(dead_both)} of 84 dimensions are identically zero across all 70,000 "
    "samples (dead ReLU units); effective dimensionality is "
    f"{84-len(dead_both)}. Constant columns will break any method that divides "
    "by per-feature variance.",
    "Activations are unbounded above (max ~27) and not standardized."],
  "dead_dimensions_all_zero_everywhere": dead_both.tolist(),
}
with open(OUT + 'EmbedMNIST_metadata.json', 'w') as f:
    json.dump(meta, f, indent=2)

h = hashlib.sha256(open(OUT+'EmbedMNIST.npz','rb').read()).hexdigest()[:16]
print(f'\nsaved EmbedMNIST.npz  sha256[:16]={h}')
