import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from anomaly_pipeline import AnomalyTransformer
from sti_pipeline import STITransformer

BASE={'AI4I':['Type','air_temperature','process_temperature','rotational_speed','torque','tool_wear'], 'CMAPSS':['operational_setting_1','operational_setting_2']+[f'sensor_{i}' for i in [2,3,4,6,7,8,9,11,12,13,14,15,17,20,21]]}
SENSORS=[f'sensor_{i}' for i in [2,3,4,7,8,11,12,13,15]]
ENGINEERED={'AI4I':['temperature_difference','thermal_efficiency_ratio','mechanical_power','tool_wear_stress'], 'CMAPSS':[f'{s}_{suffix}' for s in SENSORS for suffix in ['rolling_mean','rolling_std','degradation_rate']]}
OTHER={'AI4I':['IF_Anomaly','IF_Score','LOF_Anomaly','LOF_Score','OCSVM_Anomaly','OCSVM_Score','DBSCAN_Anomaly','Consensus_Anomaly_Score','Anomaly_Confidence_Score','Sensor_Variability'], 'CMAPSS':['IF_Anomaly','IF_Score','LOF_Anomaly','LOF_Score','OCSVM_Anomaly','OCSVM_Score','DBSCAN_Anomaly','Consensus_Anomaly_Score','Anomaly_Confidence_Score','Anomaly_Trust','Sensor_Variability','Sensor_Stability']}
TARGET={'AI4I':'Machine failure','CMAPSS':'RUL'}
REPRESENTATIONS=['Baseline','Engineered Only','STI Only','Engineered + STI','Trust','Trust+']
def feature_sets(dataset):
    b,e,o=BASE[dataset],ENGINEERED[dataset],OTHER[dataset]
    return dict(zip(REPRESENTATIONS,[b,b+e,b+['STI'],b+e+['STI'],b+o+['STI'],b+o+['STI']+e]))

def engineer(X,dataset):
    out=pd.DataFrame(index=X.index)
    if dataset=='AI4I':
        if (X.air_temperature<=0).any(): raise ValueError('Nonpositive absolute temperature')
        out['temperature_difference']=X.process_temperature-X.air_temperature
        out['thermal_efficiency_ratio']=X.process_temperature/X.air_temperature
        out['mechanical_power']=X.torque*X.rotational_speed
        out['tool_wear_stress']=X.tool_wear**2
    else:
        if not X.index.is_unique or X.duplicated(['unit_number','cycle']).any(): raise ValueError('Duplicate rows or cycles')
        ordered=X.sort_values(['unit_number','cycle'])
        if not ordered.groupby('unit_number').cycle.diff().dropna().eq(1).all() or not ordered.groupby('unit_number').cycle.min().eq(1).all(): raise ValueError('Complete contiguous engine histories required')
        for s in SENSORS:
            g=ordered.groupby('unit_number',sort=False)[s]
            out[f'{s}_rolling_mean']=g.transform(lambda v:v.rolling(5,min_periods=1).mean())
            out[f'{s}_rolling_std']=g.transform(lambda v:v.rolling(5,min_periods=1).std(ddof=1)).fillna(0)
            out[f'{s}_degradation_rate']=g.diff().fillna(0)
    return out[ENGINEERED[dataset]]

class FeaturePipeline(BaseEstimator,TransformerMixin):
    def __init__(self,dataset,representation='Trust+',seed=42):
        self.dataset=dataset
        self.representation=representation
        self.seed=seed
    def fit(self,X,y=None):
        self.columns_=feature_sets(self.dataset)[self.representation]
        if 'STI' in self.columns_:
            self.anomaly_=AnomalyTransformer(BASE[self.dataset],self.dataset,self.seed).fit(X)
            self.sti_=STITransformer(self.dataset).fit(X)
        return self
    def transform(self,X):
        out=X[BASE[self.dataset]].copy()
        if any(c in self.columns_ for c in ENGINEERED[self.dataset]):
            out=pd.concat([out,engineer(X,self.dataset)],axis=1)
        if 'STI' in self.columns_:
            a=self.anomaly_.transform(X)
            raw=X[BASE[self.dataset] if self.dataset=='AI4I' else [f'sensor_{i}' for i in range(1,22)]]
            s=self.sti_.transform(pd.concat([raw,a],axis=1))
            out=pd.concat([out,a,s],axis=1)
        result=out[self.columns_]
        if not np.isfinite(result.to_numpy(dtype=float)).all(): raise ValueError('Nonfinite predictors')
        return result
