import torch
import torch.nn as nn
import numpy as np
import sklearn
from sklearn.cluster import MiniBatchKMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

# ---------- Build the NN ----------
ZERO, ONE = 0x30, 0x31          # '0' and '1'
def label(seq):
    """1 if the number of 0x31 is even (but not 0) or if 0x30 0x30 occurs."""
    ones = sum(b == ONE for b in seq)
    double_zero = any(a == ZERO and b == ZERO for a, b in zip(seq, seq[1:]))
    return int((ones % 2 == 0 and ones > 0) or double_zero)

def make_data(n, length=16, p_other=0.1):
    """Mostly '0'/'1', with a few arbitrary bytes so the other embeddings get trained."""
    bits = torch.randint(0, 2, (n, length)) + ZERO
    other = torch.randint(0, 256, (n, length))
    X = torch.where(torch.rand(n, length) < p_other, other, bits)
    y = torch.tensor([label(s.tolist()) for s in X], dtype=torch.float32)
    return X, y

class ByteRNN(nn.Module):
    def __init__(self, emb_dim=3, hidden=8):
        super().__init__()
        self.emb = nn.Embedding(256, emb_dim)                     # byte -> R^3
        self.rnn = nn.GRU(emb_dim, hidden, batch_first=True)      # gated recurrence, see below
        self.out = nn.Linear(hidden, 1)                           # last hidden state -> R^1 (logit)

    def forward(self, x):                                         # x: (batch, T) integers in 0..255
        _, h_last = self.rnn(self.emb(x))                         # h_last: (1, batch, hidden)
        return self.out(h_last[0]).squeeze(-1)  

def build_initial(name):
    torch.manual_seed(0)
    X_train, y_train = make_data(5000)
    X_test, y_test = make_data(1000)
    print("positive rate (train):", y_train.mean().item())
    model = ByteRNN()          # or ByteGRU(), same constructor arguments as when you trained
    
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for step in range(1, 1001):
        opt.zero_grad()
        loss = loss_fn(model(X_train), y_train)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                acc = ((model(X_test) > 0).float() == y_test).float().mean().item()
            print(f"step {step:4d} | loss {loss.item():.4f} | test acc {acc:.2%}")
    torch.save(model.state_dict(), name)
    return model
    
def reload_model(name):
    model = ByteRNN() # or ByteGRU(), same constructor arguments as when you trained
    model.load_state_dict(torch.load(name))
    model.eval()
    return model

#------- Helpers ----------------
def successors(model, S):
    """
    Sa[k, a] = m(a, S[k]): the hidden state after reading byte a from state S[k].
    S: (N, n) array. Returns an array of shape (N, 256, n).
    """
    model.eval()
    Ht = torch.tensor(S, dtype=torch.float32)[None]                # (1, N, n)
    res = []
    with torch.no_grad():
        for a in range(256):
            x = model.emb.weight[a].expand(len(S), 1, -1)          # (N, 1, emb)
            _, h1 = model.rnn(x, Ht)                               # h1: (1, N, n)
            res.append(h1[0].numpy())
    return np.stack(res, axis=1).astype(np.float64)

def collect_states(model, X):
    """
    All hidden states h_0, h_1, ..., h_T met while reading the sequences in X.
    X: (batch, T) integer tensor. Returns an array of shape (N, n).
    """
    model.eval()
    with torch.no_grad():
        out, _ = model.rnn(model.emb(X))                # (batch, T, n): h_1..h_T
        H = out.reshape(-1, out.shape[-1])
        H = torch.cat([torch.zeros(1, H.shape[1]), H])  # h_0 = 0
    return np.unique(H.numpy().astype(np.float64), axis=0)

def final_states(model, S):
    """
    compute the filter (clf) corresponding to the final states in the set S with respect to the model
    """
    model.eval()
    with torch.no_grad():
        logits = model.out(torch.tensor(S, dtype=torch.float32)).squeeze(-1)
    return logits.numpy() > 0


def hyperplane_from_pipeline(clf: Pipeline) -> tuple[np.ndarray, float]:
    """Return (w_raw, b_raw) in R^n such that x @ w_raw + b_raw >= 0 predicts class A."""
    svm: LinearSVC = clf.named_steps["linearsvc"]
    w = svm.coef_.ravel().astype(np.float64)
    b = float(svm.intercept_[0])

    if "standardscaler" in clf.named_steps:
        scaler: StandardScaler = clf.named_steps["standardscaler"]
        scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
        w = w / scale
        b = b - float(np.dot(w, scaler.mean_))

    return w, b


def predict(x: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """
    Classify a single vector (n,) or batch (..., n) in R^n using w^T x + b >= 0.
    Returns shape x.shape[:-1]: () for (n,), (K,) for (K, n), (N, m) for (N, m, n).
    """
    scores = x @ w + b
    return scores >= 0.0

def compose_mask(in_q, in_q_x):
    out = np.zeros_like(in_q, dtype=bool)
    out[in_q] = in_q_x
    return out

def split_states(model, H, Ha, state, state_a, q):
    """
    On veut couper l'ensemble des h in H | state[h] = q (= l'ensemble des Hq)
    en deux sous ensembles. Les premiers garderons state[h] = q
    les seconds auront le nouvel état max(state)+1

    Le principe, couper Hq selon leur futur. Pour cela, on commence par
    couper les futurs de Hq en deux. Cela permet de classifier les Hq en deux catégories
    on trouve la meilleure coupe par un hyperplan (w,h) entre les deux catégories dans Hq
    """

    in_q = (state == q) #les h dans q. 
    Hq = H[in_q]
    Q = np.max(state)

    #on partage en deux les futurs, et on les étiquette
    km = MiniBatchKMeans(n_clusters=2, batch_size=4096, n_init="auto", random_state=0,)
    labels_in_future = km.fit_predict(state_a[in_q]) #tableau de shape | in_Hq |

    X_train = Hq  # shape (|Hq|, n)
    y_train = labels_in_future

    clf = make_pipeline( StandardScaler(),  # au cas où il y un souci sur les coefficients
        LinearSVC(C=1.0, random_state=0),)
    clf.fit(X_train, y_train)
    labels_in_H = clf.predict(X_train)
    state[compose_mask(in_q, labels_in_H == 1)] = (Q+1)

    print(f"Agreement on Hq: {clf.score(X_train, y_train):.4f}") 
    #pour voir si la partition dans l'espace des futurs s'accorde avec celle dans les H

    #mise a jour des états pour les futurs
    w_raw, b_raw = hyperplane_from_pipeline(clf)
    a_in_q = state_a == q
    Haq = Ha[a_in_q]
    labels_in_H_par_futur = predict(Haq, w_raw, b_raw)
    state_a[compose_mask(a_in_q, labels_in_H_par_futur == 1)] = Q+1

#------------ Main experiment ------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    X_train, y_train = make_data(5000)
    X_test, y_test = make_data(1000)
    model = reload_model("byte_rnn.pt") #build_initial("byte_rnn.pt")

    H = collect_states(model, X_train) 
    #H is the set of all hidden states
    # is an array of shape N x n, N (hidden states) vectors in R^n
    Ha = successors(model, H) 
    #Ha is an array of shape N x 256 x n, Sa[q][a] is the future of H[q] after reading letter a. 
    
    final_states_in_H = final_states(model, H) 
    state = final_states_in_H.astype(np.int32)
    #state maps each h in H to its state (that is the index of the partition it belongs to)

    """
    a ce point là, on a notre première partition 
    (d'un coté les non terminaux, de l'autre les terminaux)
    les terminaux = 1, les non terminaux = 0
    """    
    state_a = final_states(model, Ha).astype(np.int32)  
    #idem of futures

    #on coupe en deux une des deux classes (disons celle des terminaux = 1)
    split_states(model, H, Ha, state, state_a, np.int32(1))
    
    print(sum(state == 0), sum(state == 1), sum(state == 2))
