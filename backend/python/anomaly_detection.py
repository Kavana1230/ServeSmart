git push origin main
import sys
import json
import numpy as np
from sklearn.ensemble import IsolationForest

# Read time-series data
data = np.array(json.loads(sys.argv[1])).reshape(-1, 1)

model = IsolationForest(contamination=0.15, random_state=42)
predictions = model.fit_predict(data)

# Anomalies = -1
anomalies = [i for i, p in enumerate(predictions) if p == -1]

print(json.dumps({
    "anomalies": anomalies,
    "isAnomaly": len(anomalies) > 0
}))
