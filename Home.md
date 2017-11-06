# Infodens

The aim of the project is a toolkit that makes it easy and fast to do machine learning tasks on text.

The toolkit is developed with three goals in mind:

1- Easy to get it running.  
2- Easy to develop text related features.  
3- Easy to test the performance of those features.  

It is coded entirely in Python.

The easy way to use it, is to get a full Python distribution (Anaconda, Canopy ..etc).

Libraries used:
- NumPy
- SciPy
- NLTK (Download data for POS tagging and tokenizing)
- sciKit-learn
- Joblib (multiprocessing)
- gensim
- arff (exporting in arff format)

In addition for Language Model features, you will need to provide the path for the binaries of KenLM or SRILM. Download and compile either of them. KenLM is recommended.

## Developer's Guide 

# Adding a feature extractor

To add a new feature, simply add a new .py file in the folder ```infodens/feature_extractor```
The file should have a class that inherents the ```Feature_extractor``` class. You then proceed to create your feature extractor function which is simply a method in the class but has the decorator ```@featid(n)``` where n is the id you give to your feature. Handling the feature IDs is the responsibility of the feature creator, so add an ID that is not in use.

The feature function takes as input (other than ```self```) an ```argString``` variable, which is a string passed in the config file and is left to each feature extractor to define. And finally, the ```preprocessReq``` flag, this flag tells the function if this is a preprocessing call, in which the function calls the preprocessor to invoke the operations it needs. The preprocessor's functions are idempotent. This is done to prevent the duplication of preprocessing operations, for example POS tagging or building language models.

Finally, the feature extractor must return a Scipy sparse lil matrix with dimension ```(n x m)``` where ```n``` is the number of sentences in the input file (mandatory) and ```m``` is the feature vector's length, which can vary depending on your feature. 
Optionally, the feature extractor should return another parameter: A string describing the feature(s). For example, a list for what each feature in the feature vector represents.

So in summary, below we give an example of a simple feature:

```
class Surface_features(Feature_extractor):
    
    @featid(1)    
    def averageWordLength(self, argString, preprocessReq=0):
        '''Find average word length of every sentence and return list. '''

        if preprocessReq:
            # Request all preprocessing functions to be prepared
            self.preprocessor.getSentCount()
            self.preprocessor.gettokenizeSents()
            return 1

        # Define an empty sparse lil matrix
        aveWordLen = sparse.lil_matrix((self.preprocessor.getSentCount(), 1))

        # Loop and fill it.
        i = 0
        for sentence in self.preprocessor.gettokenizeSents():
            if len(sentence) is 0:
                aveWordLen[i] = 0
            else:
                length = sum([len(s) for s in sentence])
                aveWordLen[i] = (float(length) / len(sentence))
            i += 1

        return aveWordLen, "This feature is the Average sentence length"
```

# Adding a classifier

The toolkit provides many of scikit's classifiers. Feel free to modify the parameters for your runs in the respective file for the classifier. If you want to add your own, continue reading..

Classifiers (or regressors) are discovered by the classifier manager via being subclasses of the class ```Classifier```
  
To define one:

1- Create a new .py file in the ```classifier``` directory with the chosen name of your classifier.  
2- Define a class for your new classifier and inherit from the ```Classifier``` base class. Note that it is required to have the classifier name and its file's name to be the same (but the file name can be just a lower case version of the class name).   
3- Write a ```train``` method which will contain your classifier's definition and training. Consult the ```Classifier``` parent object to see how your class will be used and the provided classifiers for examples of implementation.  
4- If needed, Override the ```evaluate``` and ```runClassifier``` methods to provide and return the evaluation metrics required and how to run them to return the classification report.  
5- If needed, override the ```rankFeats``` method with your preferred feature ranking method for that classifier/regressor.  


# Activity diagram (toolkit pipeline)

The following activity diagram shows the pipeline of the toolkit to aid developers in modifying and extending the code to their needs.
![Activity diagram](https://github.com/ahmad-taie/infodens/blob/master/userdoc/activity.png)


