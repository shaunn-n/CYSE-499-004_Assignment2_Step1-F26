#import modules
import sklearn #for ML models and other needed functions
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

def write_csv(fileName, data):
    pass

def save_model(filename):
    pass

def nlm_model():
    #reading data
    train_y, raw_train_x = read_file('train.csv', 'label', 'text') #getting 0/1 labels and un-encoded review features for training

    test_y, raw_test_x = read_file('public_test.csv', 'label', 'text') ##getting 0/1 labels and un-encoded review features for testing

    #encoder to transform features to numerical representation
    encoder = TfidfVectorizer(min_df=15, max_df=0.5, binary=True) #encoder object

    train_x = encoder.fit_transform(raw_train_x) #encoding the training features (review text)
    test_x = encoder.transform(raw_test_x) #encoding the testing features (review text)

    nlm = LogisticRegression(class_weight='balanced', C=0.05) #using a logistic regression model since we can use a attribute to help with unbalanced data
    nlm.fit(train_x, train_y) #training
    nlm_prediction = nlm.predict(test_x) #prediction with public test data based on trained data
    nlm_accuracy = accuracy_score(test_y, nlm_prediction) #accuracy of above prediction

    print(f'Confusion Matrix: {confusion_matrix(test_y, nlm_prediction)}')

    return nlm, nlm_prediction, nlm_accuracy



def main():
    stage1_model, stage1_model_predicaiton, stage1_model_accuracy = nlm_model()
    #print(f'Model Prediction: {stage1_model_predicaiton}\n')
    print(f'Model Accuracy: {stage1_model_accuracy}')

if __name__ == '__main__':
    main()