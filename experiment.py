"""Compare learned regression against an explicit PDE-constrained inverse."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesRegressor
from model import simulate, inverse

def main():
    out=Path(__file__).resolve().parent/"results"; out.mkdir(exist_ok=True)
    train,ytrain=simulate(3500,10,noise=.02)
    reg=ExtraTreesRegressor(n_estimators=150,min_samples_leaf=2,random_state=11,n_jobs=1).fit(train,ytrain)
    train_physics=np.array([inverse(row) for row in train])
    hybrid=ExtraTreesRegressor(n_estimators=150,min_samples_leaf=12,random_state=12,n_jobs=1).fit(np.column_stack([train,train_physics]),ytrain-train_physics)
    scenarios=[("ID",(.035,.16),.02,False),("High noise",(.035,.16),.06,False),
               ("Initial condition shift",(.035,.16),.02,True),("Diffusivity OOD",(.17,.27),.02,False)]
    data=[]; summary=[]
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    for j,(label,bounds,noise,shift) in enumerate(scenarios):
        x,y=simulate(400,100+j,bounds,noise,shift)
        physics=np.array([inverse(row) for row in x])
        correction=hybrid.predict(np.column_stack([x,physics]))
        preds={"Extra Trees":reg.predict(x),"PDE inverse":physics,"Hybrid residual":np.clip(physics+correction,.005,.35)}
        for method,pred in preds.items():
            err=pred-y
            # Independent sample bootstrap of MAE with its own reproducible RNG.
            rng=np.random.default_rng(500+j)
            boot=np.mean(np.abs(err)[rng.integers(0,len(y),(1500,len(y)))],axis=1)
            summary.append([label,method,np.mean(np.abs(err)),np.sqrt(np.mean(err**2)),np.mean(err),*np.quantile(boot,[.025,.975])])
            data.extend([[label,i,method,truth,estimate] for i,(truth,estimate) in enumerate(zip(y,pred))])
            if j==3: axs[1].scatter(y,pred,s=8,alpha=.28,label=method)
    for i,method in enumerate(("Extra Trees","PDE inverse","Hybrid residual")):
        s=np.array([r[2:] for r in summary if r[1]==method],float)
        axs[0].bar(np.arange(len(scenarios))+(i-1)*.26,s[:,0],.26,label=method,
                   yerr=np.stack([s[:,0]-s[:,3],s[:,4]-s[:,0]]),capsize=3)
    axs[0].set(xticks=range(4),xticklabels=["In dist.","Noise","Initial shift","OOD"],ylabel="Mean absolute error",title="Generalization benchmark")
    axs[1].plot([.15,.28],[.15,.28],"k--",lw=1)
    axs[1].set(xlabel="True diffusivity",ylabel="Estimated diffusivity",title="Held-out diffusivities")
    for ax in axs: ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"inverse_benchmark.svg"); plt.close(fig)
    for filename,header,rows in [
        ("predictions.csv",["scenario","sample","method","alpha_true","alpha_pred"],data),
        ("metrics.csv",["scenario","method","mae","rmse","bias","mae_ci_low","mae_ci_high"],summary)]:
        with (out/filename).open("w",newline="") as f:
            w=csv.writer(f); w.writerow(header); w.writerows(rows)
    for r in summary: print(r[:5])

if __name__=="__main__": main()
