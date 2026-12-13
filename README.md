# CYSE-499-004_Assignment2_Step1-F26
Assignment 2: Sentiment Classification with Neural Language Models  

## Instructions to Run Code:
The file containing the code to create, train, and save the model can be found in stage1_notebook.ipynb  

Incase of issues with the .ipynb file, a copy of the code in a .py file can be found in:  
model_stage1/shantiwnadimi_neural-language-model.py

## Regarding Windows users:
If you are on windows instead of python3 use:
```bash
python
```
or
```bash
py
```
If you are on windows instead of pip3 use:
```bash
pip
```


### .ipynb file
Note: The .ipynb file was ran in visual studio code  

to run the .ipynb file please create a venv with:
```bash
python3 -m venv venv
```  
then activate the enviornment with:
```bash
source venv/bin/activate
```
Install the dependecies found in requirements.txt with:
```bash
pip3 install -r requirements.txt
```
Finally change the .ipynb kernel to the venv created  
More details can be found here: https://code.visualstudio.com/docs/datascience/jupyter-kernel-management  

### .py file
to run the .py file found in model_stage1/ please create a venv with:
```bash
python3 -m venv venv
```  
then activate the enviornment with:
```bash
source venv/bin/activate
```
Install the dependecies found in requirements.txt with:
```bash
pip3 install -r requirements.txt
```
Finally run the file with:
```bash
python3 shantiwnadimi_neural-language-model.py
```

## Model Checkpoint
The model checkpoint is found in model_checkpoint/  
The model and encoder was saved using the joblib module

to load the mode and encoder into a custom .py file please follow this documentation: https://www.geeksforgeeks.org/machine-learning/save-and-load-machine-learning-models-in-python-with-scikit-learn/  

model_checkpoint/ also has a load_model.py script that loads the model and encoder  
place a new .csv file that you want to predict in model_checkpoint/
then read the comments within that file if you desire to quickly predict new data using the model/encoder  

remember, you must use the venv created. The instructions to create and run the needed venv are listed above

finally run the command:
```bash
python3 load_model.py
```

## Stage 2 to run code:
For stage 2 all code is in stage2_notebook.ipynb

To run the code please follow the .ipynb instructions listed above