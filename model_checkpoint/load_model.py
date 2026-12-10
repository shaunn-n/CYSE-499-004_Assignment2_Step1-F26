import joblib
import pandas
from sklearn.metrics import accuracy_score

def read_file(fileName, label, feature):
    df = pandas.read_csv(fileName) #opening file
    label_array = df[label].to_numpy() #reading the data in the column defined by label and storing it as a 1D numpy array
    feature_array = df[feature].to_numpy() #reading the data in the column defined by feature and storing it as a 1D numpy array

    return label_array, feature_array #returning the label and feature arrays

#load saved model:
load_classifier = joblib.load(open('swn-nlm_classifier-stage1_model.pkl', 'rb'))

#load trained encoder:
load_encoder = joblib.load(open('swn-encoder-stage1_model.pkl', 'rb'))

print('Model Loaded Successfully\n')

#now you can use load_classifier with .predict() and new data in this .py file
#place new data in this folder, enter the appropriate file names, column names applicable below
#also uncomment the code below to use the model to make predictions on new data

#note: your features from new .csv files must be encoded before being used with the model
#predict_labels, raw_features = read_file('example.csv', 'label_column', 'feature_column')

#predict_features = load_encoder.transform(raw_features)

#classifier_predictions = load_classifier.predict(predict_features)
#classifier_accuracy = accuracy_score(predict_labels, classifier_predictions)

#print(f'Model Accuracy: {classifier_accuracy}')
