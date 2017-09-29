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
- NLTK
- sciKit-learn
- gensim
- arff

In addition, for Language Model features, we went with SRILM, as it is easy to compile and use for both Windows and Unix.

Please check [this](https://github.com/rrubino/B6-SFB1102/wiki/List-of-Features) page for the list of features and their documentation.

# Developer's Guide 

To add a new feature, simply add a new .py file in the folder ```infodens/feature_extractor```
The file should have a class that inherents the ```Feature_extractor``` class. You should then proceed to create your feature extractor function which is simply a method in the class but has the decorator ```@featid(n)``` where n is the id you give to your feature. Handling the feature IDs is the responsibility of the feature creator, so add an ID that is not in use.

The feature function takes as input (other than ```self```) an ```argString``` variable, which is a string passed in the config file and is left to each feature extractor to define. And finally, the ```preprocessReq``` flag, this flag tells the function if this is a preprocessing call, in which the function calls the preprocessor to invoke the operations it needs. The preprocessor's functions are idempotent. This is done to prevent duplication of preprocessing operations, for example POS tagging or building language models.

Finally, the feature must return a Scipy sparse lil matrix with dimension ```(n x m)``` where ```n``` is the number of sentences in the input file (mandatory) and ```m``` is the feature vector's length, which can vary depending on your feature.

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

        return aveWordLen
```

The following activity diagram shows the pipeline of the toolkit to aid developers in modifying and extending the code to their needs.
![Activity diagram](https://github.com/ahmad-taie/infodens/blob/master/userdoc/activity.png)


