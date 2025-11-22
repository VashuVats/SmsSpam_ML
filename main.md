# SPAM classify
#Bayes' Theorem -> P(A|B) = (P(B|A) * P(A)) / P(B) -> the presence of a particular feature in an email is independent of the presence of any other feature -> P(Features|Spam) = P(feature1|Spam) * P(feature2|Spam) * ... * P(featureN|Spam)

Hypotheses:P(Spam|Features): Probability that an email is spam given its features.
Likelihood: P(Features|Spam): Probability of observing the features given that the email is spam.

P(Spam|F1, F2) = (P(F2)  where P(F1, F2) = P(FF1, F2|Spam) * P(Spam)) / P(F1, 1, F2|Spam) * P(Spam) + P(F1, F2|Not Spam) * P(Not Spam)

Preprocessing standardizes the text, reduces noise, and extracts meaningful features, all of which improve the performance of the Bayes spam classifier. The steps outlined here rely on the nltk library for tasks such as tokenization, stop word removal, and stemming.punkt for tokenization and stopwords for removing common words that do not contribute to meaning 

Feature extraction transforms preprocessed SMS messages into numerical vectors suitable for machine learning algorithms

bag-of-words model:::: Each element in the vector corresponds to a term in the vocabulary, and its value indicates how often that term appears in the message.
bigrams -> some local ordering information.

CountVectorizer  -> each row represents a message and each column corresponds to a term

fit_transform() is a method that performs two key operations in sequence: it first learns the vocabulary (i.e., the set of unique terms) from the input text data and then transforms the text into a numerical feature matrix based on that learned vocabulary

GridSearchCV -> Hyperparameter tuning to get the best possible combo. 
alpha -> controls the strength of a penalty on the model's complexity ,TotalLoss = Model Error + Penalty where penalty is alpha * size of coeff . 
we find best value of alpha we use k-fold cross-validation where the training dataset is split into k equal size piece and avg out the result final lowest one is the answer .


F1 Score -> harmonic mean of Precision(false positive) and Recall(false negative) 

The preprocess_message function converts each message to lowercase, removes non-alphabetic characters, tokenizes the text, removes stop words, and applies stemming

The best_model object (which is the winning pipeline from your GridSearchCV) still has these tools inside it, saved under those exact names which are vectorized and classifier.

prediction is simply the label with the highest probability score.

enumerate(...): This is a special helper that adds a counter to the loop.