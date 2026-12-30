import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, MinMaxScaler

class STITransformer(BaseEstimator, TransformerMixin):
    def __init__(self,dataset):
        self.dataset=dataset
    def fit(self,X,y=None):
        candidates=['air_temperature','process_temperature','rotational_speed','torque','tool_wear'] if self.dataset=='AI4I' else [f'sensor_{i}' for i in range(1,22)]
        self.sensors_=[s for s in candidates if X[s].nunique()>1]
        if len(self.sensors_)<2: raise ValueError('Need at least two varying sensors')
        self.scaler_=StandardScaler().fit(X[self.sensors_])
        self.variability_scaler_=MinMaxScaler(clip=True).fit(self._dispersion(X))
        return self
    def _dispersion(self,X):
        return self.scaler_.transform(X[self.sensors_]).std(axis=1,ddof=1).reshape(-1,1)
    def transform(self,X):
        out=pd.DataFrame(index=X.index)
        cols=['IF_Score_Norm','LOF_Score_Norm','OCSVM_Score_Norm']
        cas3=X[cols].mean(axis=1)
        cas4=X[cols+['DBSCAN_Anomaly_Norm']].mean(axis=1)
        out['Anomaly_Trust']=1-cas4
        out['Sensor_Variability']=self.variability_scaler_.transform(self._dispersion(X)).ravel()
        out['Sensor_Stability']=1-out.Sensor_Variability
        out['STI']=.5*out.Anomaly_Trust+.5*out.Sensor_Stability
        out['STI_3']=.5*(1-cas3)+.5*out.Sensor_Stability
        out['STI_Category']=pd.cut(out.STI,[0,.33,.66,1],labels=['Low Trust','Medium Trust','High Trust'],include_lowest=True)
        return out
