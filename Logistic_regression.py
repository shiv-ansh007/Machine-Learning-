import math

class LogisticRegression:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = []
        self.bias = 0.0

    def _sigmoid(self, z):
        # Bound z to prevent math overflow errors
        z = max(min(z, 250), -250)
        return 1.0 / (1.0 + math.exp(-z))

    def fit(self, X, y):
        n_samples = len(X)
        n_features = len(X[0])
        
        # 1. Initialize weights and bias to zero
        self.weights = [0.0 for _ in range(n_features)]
        self.bias = 0.0

        # 2. Gradient Descent Loop
        for _ in range(self.epochs):
            dw = [0.0 for _ in range(n_features)]
            db = 0.0

            for i in range(n_samples):
                # Calculate the linear prediction: z = w*x + b
                linear_model = self.bias
                for j in range(n_features):
                    linear_model += X[i][j] * self.weights[j]

                # Apply sigmoid to get probability
                y_predicted = self._sigmoid(linear_model)

                # Calculate the difference (error)
                error = y_predicted - y[i]

                # Accumulate gradients
                for j in range(n_features):
                    dw[j] += error * X[i][j]
                db += error

            # 3. Update weights and bias
            for j in range(n_features):
                self.weights[j] -= self.lr * (dw[j] / n_samples)
            self.bias -= self.lr * (db / n_samples)

    def predict(self, X):
        predictions = []
        for i in range(len(X)):
            # Calculate the linear prediction
            linear_model = self.bias
            for j in range(len(X[0])):
                linear_model += X[i][j] * self.weights[j]
            
            # Apply sigmoid
            y_predicted = self._sigmoid(linear_model)
            
            # Convert probability to binary class (0 or 1) based on a 0.5 threshold
            class_prediction = 1 if y_predicted >= 0.5 else 0
            predictions.append(class_prediction)
            
        return predictions

def accuracy_score(y_true, y_pred):
    # Count how many predictions match the true labels perfectly
    correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
    # Divide by total number of samples
    return correct / len(y_true)
