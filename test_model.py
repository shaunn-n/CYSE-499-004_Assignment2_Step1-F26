from sklearn.feature_extraction.text import TfidfVectorizer # translate our text features into numerical representations
from sklearn.linear_model import LogisticRegression # logistic regression model for classification
from sklearn.metrics import accuracy_score, confusion_matrix
import pandas #to process .csv files easier
import joblib #to save a reloadable model

def read_file(fileName, label, feature):
    df = pandas.read_csv(fileName)
    label_array = df[label].to_numpy()
    feature_array = df[feature].to_numpy()

    return label_array, feature_array

#load saved model:
load_classifer = joblib.load(open('swn-nlm_classifier-stage1_model.pkl', 'rb'))

train_y, raw_train_x = read_file('train.csv', 'label', 'text') #getting 0/1 labels and un-encoded review features for training
test_y, raw_test_x = read_file('public_test.csv', 'label', 'text') ##getting 0/1 labels and un-encoded review features for testing

#encoder to transform features to numerical representation
encoder = TfidfVectorizer(min_df=15, max_df=0.5, binary=True) #encoder object

train_x = encoder.fit_transform(raw_train_x) #encoding the training features (review text)
test_x = encoder.transform(raw_test_x) #encoding the testing features (review text)

model_prediction = load_classifer.predict(test_x)
print(f'Accuracy: {accuracy_score(test_y, model_prediction)}')
print(f'Prediction: {model_prediction}')


