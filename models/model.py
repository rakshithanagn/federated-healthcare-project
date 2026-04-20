from sklearn.linear_model import LogisticRegression

def create_model():
    return LogisticRegression()

def train_model(model, X, y):
    model.fit(X, y)
    return model

def get_weights(model):
    return model.coef_, model.intercept_

def set_weights(model, coef, intercept):
    model.coef_ = coef
    model.intercept_ = intercept
    return model