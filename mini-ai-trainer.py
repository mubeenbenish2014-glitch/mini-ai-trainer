from abc import ABC, abstractmethod

# ── Composition Object ────────────────────────────────────────────────────────
class ModelConfig:
    def __init__(self, model_name, learning_rate=0.01, epochs=10):
        self.model_name    = model_name
        self.learning_rate = learning_rate
        self.epochs        = epochs

    def __repr__(self):
        return f"[Config] {self.model_name:<15} | lr={self.learning_rate} | epochs={self.epochs}"


# ── Abstract Base Class ───────────────────────────────────────────────────────
class BaseModel(ABC):
    model_count = 0                          # class attribute

    def __init__(self, config: ModelConfig):
        self.config = config                 # composition
        BaseModel.model_count += 1

    @abstractmethod
    def train(self, data): pass

    @abstractmethod
    def evaluate(self, data): pass


# ── Concrete Model 1 ──────────────────────────────────────────────────────────
class LinearRegressionModel(BaseModel):
    def __init__(self, config):
        super().__init__(config)             # super()

    def train(self, data):                   # method overriding
        print(f"LinearRegression: Training on {len(data)} samples "
              f"for {self.config.epochs} epochs (lr={self.config.learning_rate})")

    def evaluate(self, data):
        print("LinearRegression: Evaluation MSE = 0.042")


# ── Concrete Model 2 ──────────────────────────────────────────────────────────
class NeuralNetworkModel(BaseModel):
    def __init__(self, config, layers):
        super().__init__(config)             # super()
        self.layers = layers                 # extra instance attribute

    def train(self, data):                   # method overriding
        print(f"NeuralNetwork {self.layers}: Training on {len(data)} samples "
              f"for {self.config.epochs} epochs (lr={self.config.learning_rate})")

    def evaluate(self, data):
        print("NeuralNetwork: Evaluation Accuracy = 91.5%")


# ── Aggregation Class ─────────────────────────────────────────────────────────
class DataLoader:
    def __init__(self, dataset):
        self.dataset = dataset               # independent lifecycle

    def get_data(self):
        return self.dataset


# ── Trainer (Polymorphism) ────────────────────────────────────────────────────
class Trainer:
    def __init__(self, model: BaseModel, loader: DataLoader):
        self.model  = model                  # aggregation
        self.loader = loader

    def run(self):                           # works with ANY BaseModel → polymorphism
        data = self.loader.get_data()
        name = self.model.config.model_name
        print(f"\n--- Training {name} ---")
        self.model.train(data)
        self.model.evaluate(data)


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # configs
    lr_config  = ModelConfig("LinearRegression", learning_rate=0.01,  epochs=10)
    nn_config  = ModelConfig("NeuralNetwork",    learning_rate=0.001, epochs=20)
    print(lr_config)
    print(nn_config)

    # models
    lr_model = LinearRegressionModel(lr_config)
    nn_model = NeuralNetworkModel(nn_config, layers=[64, 32, 1])
    print(f"\nModels created: {BaseModel.model_count}")

    # shared data loader (aggregation)
    loader = DataLoader(dataset=[1, 2, 3, 4, 5])

    # polymorphic training
    for model in [lr_model, nn_model]:
        Trainer(model, loader).run()