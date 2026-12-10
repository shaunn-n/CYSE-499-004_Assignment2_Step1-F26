import joblib

#load saved model:
load_classifier = joblib.load(open('swn-nlm_classifier-stage1_model.pkl', 'rb'))

print('Model Loaded Successfully')

#now you can use load_classifier with .predict() and new data in this .py file