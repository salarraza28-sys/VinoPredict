import json
import os
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


class WineQualityClassifier:
    """End-to-end Wine Quality Classification pipeline matching wine.ipynb in OOP."""

    def __init__(
        self,
        data_path: str = "WineQT.csv",
        model_path: str = "wine_quality_model.pkl",
        heatmap_path: str = "confusion_matrix_heatmap.png",
        metadata_path: str = "model_metadata.json",
        test_size: float = 0.20,
        random_state: int = 42,
    ) -> None:
        """Initialize file paths, dataset attributes, scalers, and models."""
        try:
            self.data_path = data_path
            self.model_path = model_path
            self.heatmap_path = heatmap_path
            self.metadata_path = metadata_path
            self.test_size = test_size
            self.random_state = random_state

            self.df: pd.DataFrame | None = None
            self.clean_df: pd.DataFrame | None = None
            self.X: pd.DataFrame | None = None
            self.y: pd.Series | None = None
            self.feature_columns: list[str] = []
            self.target_column: str = ""

            self.X_train: pd.DataFrame | None = None
            self.X_test: pd.DataFrame | None = None
            self.y_train: pd.Series | None = None
            self.y_test: pd.Series | None = None

            self.scaler = StandardScaler()
            self.X_train_scaled: np.ndarray | None = None
            self.X_test_scaled: np.ndarray | None = None
            self.y_train_clean: pd.Series | None = None
            self.y_test_clean: pd.Series | None = None

            self.y_train_pred: np.ndarray | None = None
            self.y_test_pred: np.ndarray | None = None

            self.model = RandomForestClassifier(random_state=self.random_state)
            self.best_model_name: str = "Random Forest"
            self.best_uses_scaled: bool = False
            self.comparison_df: pd.DataFrame | None = None
            self.metrics: dict[str, dict[str, float]] = {}
            self.outlier_summary: dict[str, int | float] = {}
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize WineQualityClassifier: {exc}") from exc

    def load_and_clean_data(self) -> pd.DataFrame:
        """Load WineQT.csv, drop Id, check missing values, and set X and y."""
        try:
            if not os.path.exists(self.data_path):
                raise FileNotFoundError(
                    f"Dataset not found at '{self.data_path}'. "
                    "Please place 'WineQT.csv' in the project root directory."
                )

            df = pd.read_csv(self.data_path)
            if "Id" in df.columns:
                df = df.drop("Id", axis=1)

            missing_values = df.isnull().sum()
            print("Missing values per column:")
            print(missing_values)

            self.df = df.dropna().reset_index(drop=True)
            self.X = self.df.iloc[:, :-1]
            self.y = self.df.iloc[:, -1]
            self.feature_columns = list(self.X.columns)
            self.target_column = str(self.df.columns[-1])

            print(
                f"\n[Load & Clean] Loaded {len(self.df)} rows and {self.df.shape[1]} columns "
                f"({self.X.shape[1]} features + '{self.target_column}')."
            )
            return self.df
        except Exception as exc:
            print(f"[Error - load_and_clean_data]: {exc}")
            raise

    def remove_outliers_and_scale(self) -> pd.DataFrame:
        """Remove Z-score >= 3 outliers and apply StandardScaler on the cleaned split."""
        try:
            if self.df is None:
                raise ValueError("Data not loaded. Call load_and_clean_data() first.")

            features = self.df.columns.drop(self.target_column)
            z_scores = np.abs(stats.zscore(self.df[features]))
            self.clean_df = self.df[(z_scores < 3).all(axis=1)].reset_index(drop=True)

            removed_rows = int(self.df.shape[0] - self.clean_df.shape[0])
            removed_pct = float((removed_rows / self.df.shape[0]) * 100)
            self.outlier_summary = {
                "original_rows": int(self.df.shape[0]),
                "cleaned_rows": int(self.clean_df.shape[0]),
                "removed_rows": removed_rows,
                "removed_percent": round(removed_pct, 2),
            }

            print(f"\nOriginal dataset shape: {self.df.shape}")
            print(f"Dataset shape after removing outliers: {self.clean_df.shape}")
            print(f"Removed {removed_rows} outlier rows ({removed_pct:.2f}% of data).")

            X_clean = self.clean_df.drop(self.target_column, axis=1)
            y_clean = self.clean_df[self.target_column]

            X_train_c, X_test_c, self.y_train_clean, self.y_test_clean = train_test_split(
                X_clean,
                y_clean,
                test_size=self.test_size,
                random_state=self.random_state,
            )

            self.X_train_scaled = self.scaler.fit_transform(X_train_c)
            self.X_test_scaled = self.scaler.transform(X_test_c)
            return self.clean_df
        except Exception as exc:
            print(f"[Error - remove_outliers_and_scale]: {exc}")
            raise

    def split_and_train(self) -> RandomForestClassifier:
        """Train baseline RandomForest on original data and scaled RandomForest on cleaned data."""
        try:
            if self.X is None or self.y is None:
                raise ValueError("Data not loaded. Call load_and_clean_data() first.")
            if self.X_train_scaled is None or self.X_test_scaled is None:
                self.remove_outliers_and_scale()

            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                self.X,
                self.y,
                test_size=self.test_size,
                random_state=self.random_state,
            )

            self.model = RandomForestClassifier(random_state=self.random_state)
            self.model.fit(self.X_train, self.y_train)

            orig_train_acc = accuracy_score(self.y_train, self.model.predict(self.X_train))
            orig_test_acc = accuracy_score(self.y_test, self.model.predict(self.X_test))

            scaled_model = RandomForestClassifier(random_state=self.random_state)
            scaled_model.fit(self.X_train_scaled, self.y_train_clean)
            scaled_train_acc = accuracy_score(
                self.y_train_clean, scaled_model.predict(self.X_train_scaled)
            )
            scaled_test_acc = accuracy_score(
                self.y_test_clean, scaled_model.predict(self.X_test_scaled)
            )

            print("\n--- Baseline Random Forest ---")
            print(f"Original Data -> Train Accuracy: {orig_train_acc:.2f} | Test Accuracy: {orig_test_acc:.2f}")
            print(
                f"Cleaned & Scaled -> Train Accuracy: {scaled_train_acc:.2f} | "
                f"Test Accuracy: {scaled_test_acc:.2f}"
            )
            return self.model
        except Exception as exc:
            print(f"[Error - split_and_train]: {exc}")
            raise

    def compare_all_models(self) -> pd.DataFrame:
        """Compare all 9 classifiers from wine.ipynb on original vs cleaned & scaled data."""
        try:
            if (
                self.X_train is None
                or self.X_test is None
                or self.X_train_scaled is None
                or self.X_test_scaled is None
            ):
                raise ValueError("Datasets not prepared. Call split_and_train() first.")

            all_models = {
                "Random Forest": RandomForestClassifier(random_state=self.random_state),
                "Extra Trees": ExtraTreesClassifier(random_state=self.random_state),
                "Gradient Boosting": GradientBoostingClassifier(random_state=self.random_state),
                "AdaBoost": AdaBoostClassifier(random_state=self.random_state),
                "K-Nearest Neighbors": KNeighborsClassifier(),
                "Support Vector Machine (SVC)": SVC(random_state=self.random_state),
                "Logistic Regression": LogisticRegression(
                    max_iter=1000, random_state=self.random_state
                ),
                "Decision Tree": DecisionTreeClassifier(random_state=self.random_state),
                "Gaussian Naive Bayes": GaussianNB(),
            }

            all_results = []
            for name, clf in all_models.items():
                clf.fit(self.X_train, self.y_train)
                orig_acc = float(accuracy_score(self.y_test, clf.predict(self.X_test)))

                clf.fit(self.X_train_scaled, self.y_train_clean)
                scaled_acc = float(
                    accuracy_score(self.y_test_clean, clf.predict(self.X_test_scaled))
                )

                all_results.append(
                    {
                        "Model": name,
                        "Accuracy (Original Data)": orig_acc,
                        "Accuracy (Cleaned & Scaled)": scaled_acc,
                    }
                )

            results_df = pd.DataFrame(all_results)
            results_df["Best Accuracy"] = results_df[
                ["Accuracy (Original Data)", "Accuracy (Cleaned & Scaled)"]
            ].max(axis=1)
            results_df = results_df.sort_values(by="Best Accuracy", ascending=False).reset_index(
                drop=True
            )
            self.comparison_df = results_df

            presentation_df = results_df.copy()
            for col in [
                "Accuracy (Original Data)",
                "Accuracy (Cleaned & Scaled)",
                "Best Accuracy",
            ]:
                presentation_df[col] = presentation_df[col].map(lambda x: f"{x * 100:.2f}%")

            print("\n--- Comprehensive Model Comparison ---")
            print(presentation_df.to_string(index=False))

            # Keep Random Forest on original data as best_rf_model (matching wine.ipynb)
            self.best_model_name = "Random Forest"
            self.model = RandomForestClassifier(random_state=self.random_state)
            self.model.fit(self.X_train, self.y_train)
            return self.comparison_df
        except Exception as exc:
            print(f"[Error - compare_all_models]: {exc}")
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

            print("\n--- Model Evaluation (Random Forest - Original Data) ---")
            for split_name, m in self.metrics.items():
                print(
                    f"[{split_name.upper()}] Accuracy: {m['accuracy']:.4f} ({m['accuracy'] * 100:.2f}%) | "
                    f"MSE: {m['mse']:.4f} | RMSE: {m['rmse']:.4f}"
                )
            print("--------------------------------------------------------\n")
            return self.metrics
        except Exception as exc:
            print(f"[Error - evaluate]: {exc}")
            raise

    def plot_confusion_matrix(self) -> dict[str, np.ndarray]:
        """Print raw & DataFrame confusion matrices for train & test and save heatmaps."""
        try:
            if (
                self.y_train is None
                or self.y_test is None
                or self.y_train_pred is None
                or self.y_test_pred is None
            ):
                raise ValueError("Evaluation predictions not available. Call evaluate() first.")

            classes = list(self.model.classes_)
            splits = [
                ("Train", self.y_train, self.y_train_pred, "Blues"),
                ("Test", self.y_test, self.y_test_pred, "YlOrRd"),
            ]
            matrices: dict[str, np.ndarray] = {}

            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            for ax, (name, y_true, y_pred, cmap) in zip(axes, splits):
                cm = confusion_matrix(y_true, y_pred, labels=classes)
                matrices[name.lower()] = cm

                cm_df = pd.DataFrame(
                    cm,
                    index=[f"Actual {c}" for c in classes],
                    columns=[f"Predicted {c}" for c in classes],
                )
                print(f"--- {name} Confusion Matrix (NumPy Array) ---")
                print(cm)
                print(f"\n--- {name} Confusion Matrix (DataFrame View) ---")
                print(cm_df)
                print("-------------------------------------------------\n")

                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap=cmap,
                    xticklabels=classes,
                    yticklabels=classes,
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
        """Persist the trained model to .pkl and save evaluation metadata for app.py."""
        try:
            with open(self.model_path, "wb") as file:
                pickle.dump(self.model, file)

            metadata = {
                "best_model": self.best_model_name,
                "metrics": self.metrics,
                "outlier_summary": self.outlier_summary,
                "comparison": (
                    self.comparison_df.to_dict(orient="records")
                    if self.comparison_df is not None
                    else []
                ),
                "heatmap_path": self.heatmap_path,
            }
            with open(self.metadata_path, "w", encoding="utf-8") as meta_file:
                json.dump(metadata, meta_file, indent=2)

            print(f"[Save Model] Saved trained model to '{self.model_path}' and metadata to '{self.metadata_path}'.")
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

            cols = (
                list(loaded_model.feature_names_in_)
                if hasattr(loaded_model, "feature_names_in_")
                else self.feature_columns
            )

            if sample_inputs is None:
                sample_df = pd.DataFrame(
                    [
                        [7.4, 0.70, 0.00, 1.9, 0.076, 11.0, 34.0, 0.9978, 3.51, 0.56, 9.4],
                        [7.8, 0.58, 0.02, 2.0, 0.073, 9.0, 18.0, 0.9968, 3.36, 0.57, 9.5],
                        [8.5, 0.28, 0.56, 1.8, 0.092, 35.0, 103.0, 0.9969, 3.30, 0.75, 10.5],
                    ],
                    columns=cols,
                )
            elif isinstance(sample_inputs, pd.DataFrame):
                sample_df = sample_inputs[cols]
            else:
                sample_df = pd.DataFrame(sample_inputs, columns=cols)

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
        classifier.remove_outliers_and_scale()
        classifier.split_and_train()
        classifier.compare_all_models()
        classifier.evaluate()
        classifier.plot_confusion_matrix()
        classifier.save_model()
        classifier.load_and_predict()
    except Exception as error:
        print(f"Pipeline execution failed: {error}")
