import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
def high_columns(X): return [c for c in X.select_dtypes(exclude=np.number) if X[c].nunique()>20]
def low_columns(X): return [c for c in X.select_dtypes(exclude=np.number) if X[c].nunique()<=20]
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    def fit(self,X,y=None):
        self.columns_=list(X.columns); self.maps_={c:X[c].fillna("__MISSING__").value_counts(normalize=True) for c in self.columns_}; return self
    def transform(self,X): return np.column_stack([X[c].fillna("__MISSING__").map(self.maps_[c]).fillna(0) for c in self.columns_])
    def get_feature_names_out(self,input_features=None): return np.array(self.columns_,dtype=object)
