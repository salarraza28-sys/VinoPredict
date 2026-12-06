import os
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error
from sklearn.model_selection import train_test_split


class WineQualityClassifier:
    """End-to-end Wine Quality Classification pipeline."""

    FEATURE_COLUMNS = [
        "fixed acidity",
        "volatile acidity",
        "citric acid",
        "residual sugar",
        "chlorides",
        "free sulfur dioxide",
        "total sulfur dioxide",
        "density",
        "pH",
        "sulphates",
        "alcohol",
    ]
    TARGET_COLUMN = "quality"

    def __init__(
        self,
        data_path: str = "WineQT.csv",
        model_path: str = "wine_quality_model.pkl",
        heatmap_path: str = "confusion_matrix_heatmap.png",
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> None:
        """Initialize file paths, dataset attributes, and the classifier model."""
        try:
            self.data_path = data_path
            self.model_path = model_path
            self.heatmap_path = heatmap_path
            self.test_size = test_size
            self.random_state = random_state

            self.df: pd.DataFrame | None = None
            self.X: pd.DataFrame | None = None
            self.y: pd.Series | None = None
            self.X_train: pd.DataFrame | None = None
            self.X_test: pd.DataFrame | None = None
            self.y_train: pd.Series | None = None
            self.y_test: pd.Series | None = None
            self.y_train_pred: np.ndarray | None = None
            self.y_test_pred: np.ndarray | None = None

            self.model = RandomForestClassifier(
                n_estimators=200,
                random_state=self.random_state,
            )
            self.metrics: dict[str, dict[str, float]] = {}
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize WineQualityClassifier: {exc}") from exc

    def load_and_clean_data(self) -> pd.DataFrame:
        """Load WineQT.csv and drop the Id column so 11 features + quality remain."""
        try:
            if not os.path.exists(self.data_path):
                raise FileNotFoundError(
                    f"Dataset not found at '{self.data_path}'. "
                    "Please place 'WineQT.csv' in the project root directory."
                )

            df = pd.read_csv(self.data_path)
            if "Id" in df.columns:
                df = df.drop(columns=["Id"])

            missing_cols = [
                col for col in [*self.FEATURE_COLUMNS, self.TARGET_COLUMN]
                if col not in df.columns
            ]
            if missing_cols:
                raise ValueError(f"Dataset is missing required columns: {missing_cols}")

            df = df.dropna().reset_index(drop=True)
            self.df = df
            self.X = df[self.FEATURE_COLUMNS]
            self.y = df[self.TARGET_COLUMN]

            print(
                f"[Load & Clean] Loaded {len(df)} rows and {df.shape[1]} columns "
                f"({len(self.FEATURE_COLUMNS)} features + '{self.TARGET_COLUMN}')."
            )
            return self.df
        except Exception as exc:
            print(f"[Error - load_and_clean_data]: {exc}")
            raise

    def split_and_train(self) -> RandomForestClassifier:
        """Split the dataset into train/test sets and train the RandomForestClassifier."""
        try:
            if self.X is None or self.y is None:
                raise ValueError("Data not loaded. Call load_and_clean_data() first.")

            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                self.X,
                self.y,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=self.y,
            )

            self.model.fit(self.X_train, self.y_train)
            print(
                f"[Split & Train] Trained RandomForestClassifier on "
                f"{len(self.X_train)} samples (test set: {len(self.X_test)} samples)."
            )
            return self.model
        except Exception as exc:
            print(f"[Error - split_and_train]: {exc}")
            raise

    @staticmethod
    def _compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
        """Compute accuracy, MSE, and RMSE for a given split."""
        try:
            accuracy = float(accuracy_score(y_true, y_pred))
            mse = float(mean_squared_error(y_true, y_pred))
            rmse = float(np.sqrt(mse))
            return {"accuracy": accuracy, "mse": mse, "rmse": rmse}
        except Exception as exc:
            print(f"[Error - _compute_metrics]: {exc}")
            raise

    def evaluate(self) -> dict[str, dict[str, float]]:
        """Evaluate the trained model on both train and test sets."""
        try:
            if (
                self.X_train is None
                or self.y_train is None
                or self.X_test is None
                or self.y_test is None
            ):
                raise ValueError("Model not trained. Call split_and_train() first.")

            self.y_train_pred = self.model.predict(self.X_train)
            self.y_test_pred = self.model.predict(self.X_test)

            train_metrics = self._compute_metrics(self.y_train, self.y_train_pred)
            test_metrics = self._compute_metrics(self.y_test, self.y_test_pred)
            self.metrics = {"train": train_metrics, "test": test_metrics}

            print("\n--- Model Evaluation ---")
            for split_name, m in self.metrics.items():
                print(
                    f"[{split_name.upper()}] Accuracy: {m['accuracy']:.4f} ({m['accuracy'] * 100:.2f}%) | "
                    f"MSE: {m['mse']:.4f} | RMSE: {m['rmse']:.4f}"
                )
            print("------------------------\n")
            return self.metrics
        except Exception as exc:
            print(f"[Error - evaluate]: {exc}")
            raise

    def plot_confusion_matrix(self) -> dict[str, np.ndarray]:
        """Compute train & test confusion matrices, print them, and save side-by-side heatmaps."""
        try:
            if (
                self.y_train is None
                or self.y_test is None
                or self.y_train_pred is None
                or self.y_test_pred is None
            ):
                raise ValueError("Evaluation predictions not available. Call evaluate() first.")

            labels = sorted(self.y.unique()) if self.y is not None else sorted(self.y_test.unique())
            splits = [
                ("Train", self.y_train, self.y_train_pred, "Blues"),
                ("Test", self.y_test, self.y_test_pred, "YlOrRd"),
            ]
            matrices: dict[str, np.ndarray] = {}

            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            for ax, (name, y_true, y_pred, cmap) in zip(axes, splits):
                cm = confusion_matrix(y_true, y_pred, labels=labels)
                matrices[name.lower()] = cm

                print(f"--- {name} Confusion Matrix ---")
                print(cm)
                print("------------------------------\n")

                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap=cmap,
                    xticklabels=labels,
                    yticklabels=labels,
                    ax=ax,
                )
                ax.set_title(f"VinoPredict — {name} Confusion Matrix")
                ax.set_xlabel("Predicted Quality")
                ax.set_ylabel("Actual Quality")

            plt.tight_layout()
            plt.savefig(self.heatmap_path, dpi=150)
            plt.close()

            print(f"[Confusion Matrix] Saved train & test heatmaps to '{self.heatmap_path}'.")
            return matrices
        except Exception as exc:
            print(f"[Error - plot_confusion_matrix]: {exc}")
            raise

    def save_model(self) -> str:
        """Persist the trained model to a .pkl file using pickle."""
        try:
            with open(self.model_path, "wb") as file:
                pickle.dump(self.model, file)

            print(f"[Save Model] Saved trained model to '{self.model_path}'.")
            return self.model_path
        except Exception as exc:
            print(f"[Error - save_model]: {exc}")
            raise

    def load_and_predict(
        self,
        sample_inputs: list[list[float]] | pd.DataFrame | None = None,
    ) -> np.ndarray:
        """Load the saved pickle model and predict wine quality for sample inputs."""
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"Saved model not found at '{self.model_path}'. Call save_model() first."
                )

            with open(self.model_path, "rb") as file:
                loaded_model = pickle.load(file)

            if sample_inputs is None:
                sample_df = pd.DataFrame(
                    [
                        [7.4, 0.70, 0.00, 1.9, 0.076, 11.0, 34.0, 0.9978, 3.51, 0.56, 9.4],
                        [7.8, 0.58, 0.02, 2.0, 0.073, 9.0, 18.0, 0.9968, 3.36, 0.57, 9.5],
                        [8.5, 0.28, 0.56, 1.8, 0.092, 35.0, 103.0, 0.9969, 3.30, 0.75, 10.5],
                    ],
                    columns=self.FEATURE_COLUMNS,
                )
            elif isinstance(sample_inputs, pd.DataFrame):
                sample_df = sample_inputs[self.FEATURE_COLUMNS]
            else:
                sample_df = pd.DataFrame(sample_inputs, columns=self.FEATURE_COLUMNS)

            predictions = loaded_model.predict(sample_df)

            print("--- Sample Predictions (Loaded Model) ---")
            for idx, pred in enumerate(predictions, start=1):
                print(f"Sample {idx}: Predicted Wine Quality = {pred}")
            print("-----------------------------------------\n")
            return predictions
        except Exception as exc:
            print(f"[Error - load_and_predict]: {exc}")
            raise


if __name__ == "__main__":
    try:
        classifier = WineQualityClassifier()
        classifier.load_and_clean_data()
        classifier.split_and_train()
        classifier.evaluate()
        classifier.plot_confusion_matrix()
        classifier.save_model()
        classifier.load_and_predict()
    except Exception as error:
        print(f"Pipeline execution failed: {error}")
