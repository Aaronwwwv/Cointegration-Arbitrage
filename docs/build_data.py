"""Build docs/data.json for the dashboard. Run from the repository root: python docs/build_data.py"""
import sys, json, os, warnings
sys.path.insert(0, ".")
warnings.filterwarnings("ignore"); os.environ["PYTHONWARNINGS"]="ignore"
import numpy as np, pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from src import config
from src.features import load_prices, log_returns, build_dataset_v2, build_dataset, split
from src.models import make_regressor, make_classifier, mlp_regressor, mlp_classifier
from src.walkforward import walk_forward
prices = load_prices(); rets = log_returns(prices)
X, y = build_dataset_v2(rets); (X_tr,y_tr),(X_va,y_va),(X_te,y_te) = split(X,y)
s3=json.load(open("results/selected_params_03.json")); s4=json.load(open("results/selected_params_04.json"))
def mreg(p): return mlp_regressor(hidden=tuple(p["regressor__net__hidden_layer_sizes"]),alpha=p["regressor__net__alpha"],max_iter=p["regressor__net__max_iter"])
def mclf(p): return mlp_classifier(hidden=tuple(p["net__hidden_layer_sizes"]),alpha=p["net__alpha"],max_iter=p["net__max_iter"])
regs={"train_mean":DummyRegressor(),**{n:make_regressor(n,s3["regression"][n]) for n in ["ridge","lasso","linear_svr","random_forest","grad_boosting"]},"mlp":mreg(s4["mlp_raw"])}
test={}
for n,m in regs.items(): test[n]=walk_forward(m,X,y,start="2023-01-01",end="2024-12-31").reindex(X_te.index).values
test["ensemble"]=(test["mlp"]+test["grad_boosting"]+test["random_forest"])/3
yc=(y>0).astype(int); clf={"logistic":make_classifier("logistic",s3["classification"]["logistic"]),"grad_boosting_clf":make_classifier("grad_boosting_clf",s3["classification"]["grad_boosting_clf"]),"mlp_clf":mclf(s4["mlp_clf"])}
proba={n:walk_forward(m,X,yc,start="2023-01-01",end="2024-12-31",proba=True).reindex(X_te.index).values for n,m in clf.items()}
proba["ensemble_clf"]=(proba["mlp_clf"]+proba["grad_boosting_clf"])/2
# leak demo on 2022: peers at t+1
same=rets.drop(columns=config.TARGET).shift(-1).reindex(X.index)
leak=Pipeline([("s",StandardScaler()),("r",Ridge(alpha=1.0))]).fit(same.loc[X_tr.index],y_tr).predict(same.loc[X_va.index])
honest=make_regressor("ridge",s3["regression"]["ridge"]).fit(X_tr,y_tr).predict(X_va)
w=prices.resample("W-FRI").last(); w=w/w.iloc[0]
tr=rets.loc[:"2021-12-31"]
lag={t:{"all":tr[t].shift(1).corr(tr["JPM"]),"no2020":tr[tr.index.year!=2020][t].shift(1).corr(tr[tr.index.year!=2020]["JPM"])} for t in rets.columns}
r6=lambda a:[round(float(v),6) for v in a]
data={"dates_w":[d.strftime("%Y-%m-%d") for d in w.index],"prices_w":{t:[round(float(v),4) for v in w[t]] for t in w.columns},
 "test_dates":[d.strftime("%Y-%m-%d") for d in X_te.index],"y_test":r6(y_te.values),
 "pred_test":{k:r6(v) for k,v in test.items()},"proba_test":{k:r6(v) for k,v in proba.items()},
 "val_dates":[d.strftime("%Y-%m-%d") for d in X_va.index],"y_val":r6(y_va.values),"leak_val":r6(leak),"honest_val":r6(honest),
 "lag_corr":{t:{k:round(float(v),3) for k,v in d.items()} for t,d in lag.items()},
 "corr_same_day":{t:round(float(rets.loc[:"2021-12-31",t].corr(rets.loc[:"2021-12-31","JPM"])),3) for t in rets.columns if t!="JPM"}}
for f in ["comparison_regression","comparison_direction","comparison_risk_test"]:
    data[f]=pd.read_csv(f"results/{f}.csv",index_col=0).replace({np.nan:None}).reset_index().to_dict(orient="records")
json.dump(data,open("docs/data.json","w"))
yt=y_te.values; print("R2 ens", 1-np.mean((yt-test["ensemble"])**2)/np.mean(yt**2), "leak R2", 1-np.mean((y_va.values-leak)**2)/np.mean(y_va.values**2))
print(os.path.getsize("docs/data.json"))
