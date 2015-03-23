_class_    `NeuralNet(num_nodes, classification=True, auto_encoder=False, penalty=0., learn_rate=0.01)`

The basic class that instantiates the neural network and is used for fitting data.

_num_nodes_ is the hidden layer size.

_classification_ defaults to True, setting it to False allows for regression.

_auto_encoder_ defaults to False, setting it to True allows the model to be trained as an auto encoder.

_penalty_ determines the strength of the L1 weight decay. Should be floating point number from 0 to 1.

_learn_rate_ determines how fast the model learns.

<br>
_method_ `fit(self, X, Y, rho=0., maxiter=300, anneal=False, t_0=50, dropout=False, SGD=True, batch=40, layers=[], fine_tune=False)`

This fits the network onto X data given Y targets. X should be an N by P numpy array where N is the number of observations and P is the number of features. Y can be an N by C array where C is the number of classes. Y can also be a vector of floating-point numbers for regression if _classification_ is set to False.

_X_ is the input array (n_observations, n_features).

_Y_ is the target variable array (n_observations, n_classes) or (n_observation, ).

_rho_ is the value of the momentum term. This should be anywhere from 0 to less than 1.

_maxiter_ determines for how long to train the model.

_anneal_ defaults to False. If true, update the learning rate via learning_rate /= (_t_/_t_0_) where _t_ is the current iteration and _t_0_ is set by the user.

_t_0_ is the value at which to update the learning rate. _anneal_ must be set to True.

_dropout_ defaults to False. If true, the <a href='http://arxiv.org/pdf/1207.0580v1.pdf'>dropout regularization method</a> is used. This may or may not be implemented correctly; use at own risk!

_SGD_ defaults to True and determines if Stochastic Gradient Descent should be used in fitting the model. SGD randomly samples N number of observations to fit the model each iteration. This is useful for large data sets, and often performs better than training over the entire data set.

_batch_ determines the number of observations to be used each iteration if SGD is set to True.

_layers_ should be a list of other NNet classes that are auto encoders. This is used for multi-layered networks (i.e. "deep learning"). The model will train the layers using backpropagation via "fine tuning". The auto encoder layers should be trained first (with _fine_tune_ set to False) before fine tuning them with the final classifier.

_fine_tune_ defaults to False. If set to True, _layers_ should contain a list of pre-trained auto encoders. I tested these over MNIST digits to verify they work, but use at your own risk!

<br>
_method_ `predict(X, proba=True, layers=[])`

This returns an array of predicted target values for each sample in X.

_X_ is an array of test samples with shape (n_observations, n_features).

_proba_ defaults to True and will return the predicted class probabilities with shape (n_observations, n_classes). If set to False, a 1D array (n_observations,) will be returned with the predicted class for each observation.

_layers_ should be a list of pre-trained auto encoders when predicting for a deep network.

<br>
_method_ `score(self, X_test, Y_test, layers=[])`

This method scores the model based on test data. If classification, it will return prediction accuracy. If the model is a regressor, it will return the Mean Square Error.

_X_test_ should be an array (n_observations, n_features) of test data to score on.
_Y_test_ are the target test variables.
_layers_ should be a list of pre-trained auto encoders when predicting for a deep network.