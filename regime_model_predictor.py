import pickle,numpy as np
from pathlib import Path
_P=None
def _l():
 global _P
 if _P is None and Path("data/regime_model.pkl").exists():
  _P=pickle.load(open("data/regime_model.pkl","rb"))
 return _P
def predict(f):
 p=_l()
 if p is None:return "CHOP"
 r=p["model"].predict([[f.get(c,0.)for c in p["feature_cols"]]])[0]
 return {1:"LONG",-1:"SHORT",0:"CHOP"}.get(p["label_encoder"].inverse_transform([r])[0],"CHOP")
