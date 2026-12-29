"""Numerical core for Regression Curve Lab (NumPy only)."""
from dataclasses import dataclass
from itertools import product
import numpy as np

def parse_rows(text, dimensions, weighted):
    """Read comma-, tab- or space-separated numeric pairs/triples."""
    data = []
    columns = dimensions + 1 + int(weighted)
    for index, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = [float(x) for x in line.replace(",", " ").split()]
        except ValueError:
            raise ValueError(f"第 {index} 列包含非數字，請確認資料格式。")
        if len(row) != columns:
            raise ValueError(f"第 {index} 列需要 {columns} 個數值。")
        data.append(row)
    if len(data) < 6 or len(data) > 2000:
        raise ValueError("請提供 6–2000 筆資料。")
    a = np.asarray(data, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("不接受 NaN 或無限大。")
    sigma = a[:, -1] if weighted else np.ones(len(a))
    if (sigma <= 0).any():
        raise ValueError("標準差必須大於零。")
    return a[:, :dimensions], a[:, dimensions], sigma

def powers(dim, degree):
    # All monomials of total degree <= degree; includes cross terms.
    return sorted((p for p in product(range(degree + 1), repeat=dim)
                   if sum(p) <= degree), key=lambda p: (sum(p), tuple(-x for x in p)))

def matrix(z, model, degree=1, rates=None):
    if model == "poly":
        return np.column_stack([np.prod(z ** p, axis=1) for p in powers(z.shape[1], degree)])
    if model == "sine":
        items = [np.ones(len(z))]
        for j in range(z.shape[1]):
            items += [np.sin(np.pi * z[:, j]), np.cos(np.pi * z[:, j])]
        return np.column_stack(items)
    if model == "exp":
        return np.column_stack([np.ones(len(z)), np.exp(z @ rates)])
    raise ValueError("未知模型")

def solve(A, y, sigma):
    # Weighting sqrt(W) = diag(1/sigma); solve using SVD, not inverse.
    if A.shape[0] <= A.shape[1]:
        raise ValueError("訓練資料太少：參數數目必須小於訓練筆數。")
    B = A / sigma[:, None]
    beta, _, rank, singular = np.linalg.lstsq(B, y / sigma, rcond=None)
    if rank < A.shape[1]:
        raise ValueError("設計矩陣秩不足：資料或模型參數不獨立。")
    err = (A @ beta-y)/sigma
    return beta, float(err @ err), float(singular[0]/singular[-1])

@dataclass
class Fit:
    model: str
    degree: int
    center: np.ndarray
    scale: np.ndarray
    beta: np.ndarray
    rates: np.ndarray
    cond: float
    parameters: int

    def predict(self, x):
        z = (np.asarray(x, dtype=float)-self.center)/self.scale
        return matrix(z, self.model, self.degree, self.rates) @ self.beta

def fit(x, y, sigma, model="poly", degree=1):
    x, y, sigma = np.asarray(x), np.asarray(y), np.asarray(sigma)
    center = x.mean(axis=0)
    scale = np.max(np.abs(x-center), axis=0)
    if np.any(scale == 0):
        raise ValueError("至少有一個 x 欄位沒有變化。")
    z = (x-center)/scale
    rates = np.zeros(x.shape[1])
    if model == "exp":
        # Variable projection: solve a,b exactly for each rate vector;
        # grid search followed by local coordinate refinement.
        parameters = 2 + x.shape[1]
        if len(y) <= parameters:
            raise ValueError("訓練資料不足以估計指數模型的參數。")
        best = None
        def try_rate(r):
            nonlocal best
            r = np.asarray(r, dtype=float)
            if np.linalg.norm(r) < .025 or np.any(np.abs(r) > 3):
                return
            try:
                b, loss, c = solve(matrix(z, "exp", rates=r), y, sigma)
            except ValueError:
                return
            if best is None or loss < best[0]:
                best = (loss, r.copy(), b, c)
        for candidate in product(np.linspace(-3,3,13), repeat=x.shape[1]):
            try_rate(candidate)
        if best is None:
            raise ValueError("指數模型無法求解。")
        for step in (.25,.1,.04,.015):
            for _ in range(12):
                old = best[0]
                base = best[1].copy()
                for delta in product((-step,0,step), repeat=x.shape[1]):
                    try_rate(base+delta)
                if best[0] >= old-1e-12:
                    break
        _, rates, beta, cond = best
    else:
        A = matrix(z, model, degree)
        beta, _, cond = solve(A, y, sigma)
        parameters = A.shape[1]
    return Fit(model, degree, center, scale, beta, rates, cond, parameters)

def split(n, seed=42, fraction=.25):
    order = np.random.default_rng(seed).permutation(n)
    k = min(n-2, max(2, int(round(n*fraction))))
    return np.sort(order[k:]), np.sort(order[:k])

def metrics(y, p, sigma):
    e = np.asarray(p)-y
    w = (np.min(sigma)/sigma)**2   # relative weights avoid huge scaling
    return {"rmse": float(np.sqrt(np.mean(e**2))),
            "wrmse": float(np.sqrt(np.sum(w*e**2)/np.sum(w)))}

def evaluate(x, y, sigma, train, valid, model, degree=1, weighted=True):
    s_fit = sigma[train] if weighted else np.ones(len(train))
    result = fit(x[train], y[train], s_fit, model, degree)
    pred = result.predict(x)
    return result, metrics(y[train], pred[train], sigma[train]), metrics(y[valid], pred[valid], sigma[valid])

def demo(dim=1):
    rng = np.random.default_rng(17)
    if dim == 1:
        x = np.linspace(-3,3,30)[:,None]
        y0 = 1+.4*x[:,0]-.6*x[:,0]**2+.13*x[:,0]**3
        sigma = np.where(x[:,0]>1,.95,.18)
    else:
        a,b = np.meshgrid(np.linspace(-2,2,6),np.linspace(-2,2,6))
        x = np.column_stack([a.ravel(),b.ravel()])
        y0 = 2+.7*x[:,0]-.4*x[:,1]+.8*x[:,0]*x[:,1]-.3*x[:,0]**2
        sigma = np.where(x[:,0]>0,.65,.16)
    return x, y0+rng.normal(size=len(x))*sigma, sigma


def cross_validate(x, y, sigma, model, degree=1, weighted=True, seed=42, folds=5):
    """Pooled out-of-fold prediction error; scaling and fitting repeated per fold."""
    groups=np.array_split(np.random.default_rng(seed).permutation(len(y)),folds)
    if any(len(g)==0 for g in groups): raise ValueError("資料不足以交叉驗證。")
    out=np.empty_like(y,dtype=float)
    train_y=[]; train_pred=[]; train_s=[]
    for valid in groups:
        train=np.setdiff1d(np.arange(len(y)),valid)
        f=fit(x[train],y[train],sigma[train] if weighted else np.ones(len(train)),model,degree)
        out[valid]=f.predict(x[valid])
        train_y.extend(y[train]); train_pred.extend(f.predict(x[train])); train_s.extend(sigma[train])
    return metrics(np.array(train_y),np.array(train_pred),np.array(train_s)),metrics(y,out,sigma)


def example_cases(dim):
    """Synthetic engineering-inspired datasets beyond the original demo."""
    if dim == 1:
        x=np.linspace(-np.pi,np.pi,40); s=np.full(len(x),.25)
        sine_y=2+1.5*np.sin(x)+.2*np.cos(x)+s*np.random.default_rng(66).normal(size=len(x))
        sine=(x[:,None],sine_y,s)
        x=np.linspace(0,10,30); s=np.full(len(x),.1)
        decay_y=2+8*np.exp(-.5*x)+s*np.random.default_rng(67).normal(size=len(x))
        decay=(x[:,None],decay_y,s)
        x=np.linspace(0,10,30); s=np.full(len(x),.15)
        line_y=1+2*x+s*np.random.default_rng(68).normal(size=len(x))
        s[14]=10; line_y[14]+=23
        return {"oscillation":sine,"decay":decay,"weighted_line":(x[:,None],line_y,s)}
    if dim == 2:
        X,Y=np.meshgrid(np.linspace(-2,2,7),np.linspace(-2,2,7))
        x=np.column_stack([X.ravel(),Y.ravel()]); s=np.full(len(x),.06)
        y=1+2*np.exp(-.35*x[:,0]+.5*x[:,1])+s*np.random.default_rng(69).normal(size=len(x))
        return {"double_exponential":(x,y,s)}
    raise ValueError("未知資料維度")
