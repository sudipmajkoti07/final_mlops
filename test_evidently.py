import pandas as pd
from evidently.report import Report
from evidently.metric_preset import TargetDriftPreset
from evidently import ColumnMapping

ref = pd.DataFrame({'target': [1.0, 0.0, 1.0], 'prediction': [1.0, 0.0, 1.0]})
cur = pd.DataFrame({'target': [1, 1, 1], 'prediction': [1, 1, 1]})

cm = ColumnMapping()
cm.target = 'target'
cm.prediction = 'prediction'
cm.task = 'classification'

report = Report(metrics=[TargetDriftPreset()])
report.run(reference_data=ref, current_data=cur, column_mapping=cm)
print(report.as_dict()['metrics'][0])
