import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM
from sklearn.cluster import DBSCAN

def split_indices(df, dataset, seed=42, ratios=(.70,.15,.15)):
    train, val, test = ratios
    if not np.isclose(sum(ratios),1): raise ValueError('Invalid ratios')
    if dataset == 'CMAPSS':
        units = np.sort(df.unit_number.unique())
        rng = np.random.default_rng(seed)
        units = rng.permutation(units)
        a, b = round(len(units)*train), round(len(units)*(train+val))
        parts = [np.flatnonzero(df.unit_number.isin(u)) for u in (units[:a],units[a:b],units[b:])]
    elif dataset == 'AI4I':
        y=df['Machine failure'].to_numpy()
        a, rest=train_test_split(np.arange(len(df)),test_size=val+test,stratify=y,random_state=seed)
        b,c=train_test_split(rest,test_size=test/(val+test),stratify=y[rest],random_state=seed)
        parts=[np.sort(x) for x in (a,b,c)]
    else: raise ValueError(dataset)
    assert len(np.unique(np.concatenate(parts)))==len(df)
    return dict(zip(('train','validation','test'),parts))

def cv_splitter(dataset, seed=42, folds=5):
    return GroupKFold(n_splits=folds) if dataset=='CMAPSS' else StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed)

class AnomalyTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, features, dataset, seed=42):
        self.features=features
        self.dataset=dataset
        self.seed=seed
    def fit(self, X, y=None):
        allowed = ({'Type','air_temperature','process_temperature','rotational_speed','torque','tool_wear'} if self.dataset=='AI4I' else {f'sensor_{i}' for i in range(1,22)} | {f'operational_setting_{i}' for i in range(1,4)})
        if not set(self.features)<=allowed: raise ValueError('Non-predictor column supplied')
        self.active_features_=[c for c in self.features if X[c].nunique()>1]
        self.scaler_=StandardScaler().fit(X[self.active_features_])
        z=self.scaler_.transform(X[self.active_features_])
        self.detectors_={'IF':IsolationForest(n_estimators=200,contamination=.05,random_state=self.seed,n_jobs=-1), 'LOF':LocalOutlierFactor(n_neighbors=20,contamination=.05,novelty=True), 'OCSVM':OneClassSVM(kernel='rbf',gamma='scale',nu=.05)}
        for model in self.detectors_.values(): model.fit(z)
        self.dbscan_eps_=1.5
        if self.dataset=='CMAPSS':
            distances=NearestNeighbors(n_neighbors=20).fit(z).kneighbors(z)[0][:,-1]
            self.dbscan_eps_=max(float(np.quantile(distances,.95)),1e-8)
        self.dbscan_=DBSCAN(eps=self.dbscan_eps_,min_samples=20,n_jobs=-1).fit(z)
        core=self.dbscan_.components_
        self.core_nn_=NearestNeighbors(n_neighbors=1).fit(core) if len(core) else None
        raw=self._raw(z)
        self.score_columns_=[k+'_Score' for k in self.detectors_]
        self.score_scaler_=MinMaxScaler(clip=True).fit(raw[self.score_columns_])
        return self
    def _raw(self,z):
        out={}
        for k,m in self.detectors_.items():
            out[k+'_Anomaly']=(m.predict(z)==-1).astype(int)
            out[k+'_Score']=-m.decision_function(z)
        out['DBSCAN_Anomaly']=(self.core_nn_.kneighbors(z,return_distance=True)[0][:,0]>self.dbscan_eps_).astype(int) if self.core_nn_ is not None else np.ones(len(z),dtype=int)
        return pd.DataFrame(out)
    def transform(self,X):
        z=self.scaler_.transform(X[self.active_features_])
        out=self._raw(z)
        norm=[c+'_Norm' for c in self.score_columns_]
        out[norm]=self.score_scaler_.transform(out[self.score_columns_])
        out['DBSCAN_Anomaly_Norm']=out['DBSCAN_Anomaly']
        norm.append('DBSCAN_Anomaly_Norm')
        out['Consensus_Anomaly_Score']=out[norm].mean(axis=1)
        out['Anomaly_Confidence_Score']=out[[c for c in out if c.endswith('_Anomaly')]].mean(axis=1)
        for src,dst in [('Consensus_Anomaly_Score','Anomaly_Risk'),('Anomaly_Confidence_Score','Anomaly_Confidence')]:
            out[dst]=pd.cut(out[src],[-.01,.33,.66,1],labels=['Low','Medium','High'])
        out.index=X.index
        return out
