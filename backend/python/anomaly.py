import sys, json
import numpy as np
from sklearn.ensemble import IsolationForest

data = np.array(json.loads(sys.argv[1])).reshape(-1, 1)

model = IsolationForest(contamination=0.15)
pred = model.fit_predict(data)

anomalies = [i for i, p in enumerate(pred) if p == -1]

print(json.dumps({ "anomalies": anomalies }))
