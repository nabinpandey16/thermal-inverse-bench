"""A dimensionless inverse heat problem with unknown initial mode amplitudes."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize_scalar

X = np.array([.19,.38,.63,.82])
T = np.array([0.,.035,.10,.20,.35,.55])
MODES = np.arange(1,4)

def design(alpha, x=X, t=T, modes=MODES):
    """Map initial amplitudes to flattened temperatures at (time, sensor)."""
    if alpha <= 0: raise ValueError("Positive diffusivity required")
    return (np.exp(-alpha*np.pi**2*t[:,None,None]*modes[None,None,:]**2)
            *np.sin(np.pi*x[None,:,None]*modes[None,None,:])).reshape(-1,len(modes))

def simulate(n, seed, limits=(.035,.16), noise=.02, shifted=False):
    """Independent experiment per row. Noise is in dimensionless temperature units."""
    rng=np.random.default_rng(seed)
    alpha=rng.uniform(*limits,n)
    amp=rng.uniform(-.4,.4,(n,3))
    amp[:,0]=rng.uniform(.7,1.3,n)
    if shifted:
        amp[:,1:]*=1.75
    signals=np.stack([design(a)@b for a,b in zip(alpha,amp)])
    return signals+rng.normal(0,noise,signals.shape), alpha

def inverse(y, bounds=(.005,.35)):
    """Variable projection: analytically eliminate linear nuisance amplitudes,
    then fit positive alpha via a bounded one-dimensional search."""
    y=np.asarray(y)
    def objective(alpha):
        D=design(alpha)
        b=np.linalg.lstsq(D,y,rcond=None)[0]
        return np.sum((D@b-y)**2)
    result=minimize_scalar(objective,bounds=bounds,method="bounded",options={"xatol":1e-9})
    if not result.success: raise RuntimeError("Inverse optimization failed")
    return float(result.x)
