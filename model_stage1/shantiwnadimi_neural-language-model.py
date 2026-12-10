#import modules
import sklearn #for ML models and other needed functions
from sklearn.feature_extraction.text import TfidfVectorizer # translate our text features into numerical representations
from sklearn.linear_model import LogisticRegression # logistic regression model for classification
from sklearn.metrics import accuracy_score, confusion_matrix
import pandas #to process .csv files easier
import joblib #to save a reloadable model
import seaborn # for confusion matrix
import matplotlib.pyplot as plt # for confusion matrix

#function to read .csv files with pandas
def read_file(fileName, label, feature):
    df = pandas.read_csv(fileName) #opening file
    label_array = df[label].to_numpy() #reading the data in the column defined by label and storing it as a 1D numpy array
    feature_array = df[feature].to_numpy() #reading the data in the column defined by feature and storing it as a 1D numpy array

    return label_array, feature_array #returning the label and feature arrays

#function to write the prediction labels into public_test_predict.csv
def write_csv(data):
    df = pandas.read_csv('public_test.csv') #opening the public_test.csv file to get the ID values
    id_column = df['id'].to_numpy() #reading the data in the id column and storing it as a 1D numpy array

    new_data = {'id': id_column, 'predicted_label': data} #making a dictionary to convert to data frame, 1 column is for id values and the other column is for the predicted labels
    new_df = pandas.DataFrame(new_data) #making dataframe
    new_df.to_csv('public_test_predictions.csv', index=False) #writing the data frame to a .csv file, index=False is to avoid index numbers mixing with the id values in the same column

#function to save the model for model_checkpoint/
def save_model(filename, model):
    joblib.dump(model, open(filename, 'wb')) #writing the model to a file

#function to read the labels and features from train.csv and public_test.csv
#the features are encoded into numerical representations using TfidVectorizer
#then a LogisticRegression model is used as a classifer
#the model is trained on the train.csv data and tested with the public_test.csv data
#the function returns the model, model predictions, accuracy, and model confusion matrix based on the predictions made
def nlm_model():
    #reading data
    train_y, raw_train_x = read_file('train.csv', 'label', 'text') #getting 0/1 labels and un-encoded review features for training

    test_y, raw_test_x = read_file('public_test.csv', 'label', 'text') #getting 0/1 labels and un-encoded review features for testing

    #encoder to transform features to numerical representation
    #currently the features are all raw text, for a ML model to process this they must be encoded into numerial representations
    #TfidVectorizer analyzes text and determines the importance of words based on frequency
    #it also determines what words should have higher weights based on commonality or rarity
    #min_df ignores features that have a frequency lower than what is set
    #max_df ignores features that have a frequency higher than that is set
    #binary=True maximizes the term frequency count to 1, if a word isn't seen in a text the associated term frequency to 0
    encoder = TfidfVectorizer(min_df=15, max_df=0.5, binary=True) #encoder object

    #.fit_transform() learns features and determines weights based on the training data and returns a matrix of features and weights
    train_x = encoder.fit_transform(raw_train_x) #encoding the training features (review text from train.csv)
    #.transform() uses the learned features and weights and returns a matrix of features and weights now based on testing data
    test_x = encoder.transform(raw_test_x) #encoding the testing features (review text from public_test.csv)

    #using a logistic regression model since we can use a parameter to help with unbalanced data
    #class_weight='balanced' helps with unbalanced data, during training it penalizes the model more when it incorrectly predicts labels that are the minority
    #C corresponds to the inverse of regularization strength, so with < 1 we are raising the regularization stregth (increasing penalty)
    nlm = LogisticRegression(class_weight='balanced', C=0.05)
    nlm.fit(train_x, train_y) #training
    nlm_prediction = nlm.predict(test_x) #prediction with public test data based on trained data
    nlm_accuracy = accuracy_score(test_y, nlm_prediction) #accuracy of above prediction

    model_cm = confusion_matrix(test_y, nlm_prediction) #confusion matrix based on true test data labels and prediction

    return nlm, nlm_prediction, nlm_accuracy, model_cm

#main function
def main():
    #calling the model function to get the model, model prediction on the public_test.csv data, the model accuracy, and the model confusion matrix
    stage1_model, stage1_model_predicaiton, stage1_model_accuracy, stage1_cm = nlm_model()
    print(f'Model Accuracy: {stage1_model_accuracy}\n')

    #creating a heat map for easy visualization of the confusion matrix
    stage1_heatmap = seaborn.heatmap(stage1_cm, annot=True, fmt='d')
    stage1_heatmap.set(xlabel= 'Predicted Label', ylabel= 'Actual Label')
    stage1_heatmap.set_title(f'Confusion Matrix: Accuracy is {stage1_model_accuracy}')
    plt.show()

    #writing the predictions to public_test_predictions.csv
    write_csv(stage1_model_predicaiton)
    print('ID/Model Predictions written to: public_test_predictions.csv\n')

    #saving the model to be placed in model_checkpoint/
    save_model('swn-nlm_classifier-stage1_model.pkl', stage1_model)
    print('Classifier model saved as: swn-nlm_classifier-stage1_model.pkl\n')


if __name__ == '__main__':
    main()