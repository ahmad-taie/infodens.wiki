# Infodens

## Developer's Guide 

# Adding a feature extractor

To add a new feature, simply add a new .py file in the folder ```infodens/feature_extractor```
The file should have a class that inherits from the ```Feature_extractor``` class. You then proceed to create your feature extractor function which is simply a method in the class that has the decorator ```@featid(n)``` where n is the id you give to your feature. Handling the feature IDs is the responsibility of the feature creator, so add an ID that is not in use.

The feature function takes as input (other than ```self```) an ```argString``` variable, which is a string passed in the config file and is left to each feature extractor to define. And finally, the ```preprocessReq``` flag, this flag tells the function if this is a preprocessing call, in which the function calls the preprocessor to invoke the operations it needs. The preprocessor's functions are idempotent. This is done to prevent the duplication of preprocessing operations, for example, POS tagging or building language models, as they are parallel processed before extraction, and then shared during the parallel processed feature extraction process.

Finally, the feature extractor must return 2 Scipy sparse lil matrices with dimensions ```(n x m)``` and ```(l x m)``` where ```n``` is the number of sentences in the training input file (mandatory), ```l``` is the number of sentences in the test input file and ```m``` is the feature vector's length, which can vary depending on your feature. 
Optionally, the feature extractor should return another parameter: A string describing the feature(s). For example, a list for what each feature in the feature vector represents. For learned features, the preprocessor gives access to the labels of the training set only which can then, along with the training sentences, be used to learn a text representation. The learned model can then be used to extract a representation for the test set.

So in summary, below we give an example of a simple feature:

```
class Surface_features(Feature_extractor):
    
    def getSentLen(self, sentences):
        sentLen = []
        for sent in sentences:
            sentLen.append(len(sent))
        return sparse.lil_matrix(sentLen).transpose()

    @featid(10)
    def sentenceLength(self, argString, preprocessReq=0):
        '''Find length of every sentence and return list. '''

        if preprocessReq:
            # Request all preprocessing functions to be prepared
            self.preprocessor.gettokenizeSents()
            self.testPreprocessor.gettokenizeSents()
            return 1

        sentLen = self.getSentLen(self.preprocessor.gettokenizeSents())
        testSentLen = self.getSentLen(self.testPreprocessor.gettokenizeSents())

        return sentLen, testSentLen, "Sentence Length"

```

# Adding a classifier

The toolkit provides many of scikit's classifiers and a Keras classifier. Feel free to modify the parameters for your runs in the respective file for the classifier. If you want to add your own, continue reading..

Classifiers (or regressors) are discovered by the classifier manager via being subclasses of the class ```Classifier```
  
To define one:

1- Create a new .py file in the ```classifier``` directory with the chosen name of your classifier.  
2- Define a class for your new classifier and inherit from the ```Classifier``` base class. Note that it is required to have the classifier name and its file's name to be the same (but the file name can be just a lower case version of the class name).   
3- Write a ```train``` method which will contain your classifier's definition and training. Consult the ```Classifier``` parent object to see how your class will be used and the provided classifiers for examples of implementation.  
4- If needed, Override the ```evaluate``` and ```runClassifier``` methods to provide and return the evaluation metrics required and how to run them to return the classification report.  
5- If needed, override the ```rankFeats``` method with your preferred feature ranking method for that classifier/regressor.  

# Adding an output format 

To add a custom output format, the file to edit is the ```format_writer.py``` and the steps are as follows:

1- Add a class method to the class ```Format_writer``` which takes the arguments:  ```X, Y, theFile``` namely the input matrix, output labels, and the name of the output file respectively.   
2- Write the method's code that is responsible for creating the file and writing the features.   
3- To make it callable, give a name to the format, and in the class's ```__init__``` method, add the new method and its name in the ```self.formatwriters``` dictionary. The key is a string of the format name, which is also used to request that format in the configuration file, and the value is the method.   

# Activity diagram (toolkit pipeline)

The following activity diagram shows the pipeline of the toolkit to aid developers in modifying and extending the code to their needs.
![Activity diagram](https://github.com/ahmad-taie/infodens/blob/master/userdoc/activity.png)


