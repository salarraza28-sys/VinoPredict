import json
import os
import pickle
from http.server import BaseHTTPRequestHandler, HTTPServer
import pandas as pd


class VinoPredictService:
    """Object-oriented service encapsulating model loading and prediction logic."""

    def __init__(
        self,
        model_path: str = "wine_quality_model.pkl",
        metadata_path: str = "model_metadata.json",
        heatmap_path: str = "confusion_matrix_heatmap.png",
        template_path: str = os.path.join("templates", "index.html"),
    ) -> None:
        """Initialize paths and load the trained pickle model and metadata."""
        try:
            self.model_path = model_path
            self.metadata_path = metadata_path
            self.heatmap_path = heatmap_path
            self.template_path = template_path
            self.model = self.load_model()
            self.feature_columns = list(self.model.feature_names_in_)
            self.metadata = self.load_metadata()
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize VinoPredictService: {exc}") from exc

    def load_metadata(self) -> dict:
        """Load evaluation metrics, outlier summary, and model comparison metadata."""
        try:
            if not os.path.exists(self.metadata_path):
                return {}
            with open(self.metadata_path, "r", encoding="utf-8") as file:
                return json.load(file)
        except Exception as exc:
            print(f"[Error - load_metadata]: {exc}")
            return {}

    def get_heatmap_bytes(self) -> bytes:
        """Read and return the saved confusion matrix heatmap PNG bytes."""
        try:
            if not os.path.exists(self.heatmap_path):
                raise FileNotFoundError(
                    f"Heatmap not found at '{self.heatmap_path}'. Run 'python main.py' first."
                )
            with open(self.heatmap_path, "rb") as file:
                return file.read()
        except Exception as exc:
            print(f"[Error - get_heatmap_bytes]: {exc}")
            raise

    def load_model(self):
        """Load the trained RandomForestClassifier from disk."""
        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"Model file '{self.model_path}' not found. Run 'python main.py' first."
                )
            with open(self.model_path, "rb") as file:
                return pickle.load(file)
        except Exception as exc:
            print(f"[Error - load_model]: {exc}")
            raise

    def get_index_html(self) -> bytes:
        """Read and return the HTML frontend bytes."""
        try:
            if not os.path.exists(self.template_path):
                raise FileNotFoundError(f"Template not found at '{self.template_path}'.")
            with open(self.template_path, "rb") as file:
                return file.read()
        except Exception as exc:
            print(f"[Error - get_index_html]: {exc}")
            raise

    def get_model_info(self) -> dict:
        """Return metadata about the loaded classification model and benchmark results."""
        try:
            return {
                "model_type": type(self.model).__name__,
                "features": self.feature_columns,
                "classes": [int(c) for c in self.model.classes_],
                "metrics": self.metadata.get("metrics", {}),
                "outlier_summary": self.metadata.get("outlier_summary", {}),
                "comparison": self.metadata.get("comparison", []),
            }
        except Exception as exc:
            print(f"[Error - get_model_info]: {exc}")
            raise

    @staticmethod
    def classify_tier(score: int) -> str:
        """Map numeric quality score to a human-readable quality tier."""
        try:
            if score >= 7:
                return "Premium Quality"
            if score == 6:
                return "Good Quality"
            if score == 5:
                return "Average Quality"
            return "Below Average Quality"
        except Exception as exc:
            print(f"[Error - classify_tier]: {exc}")
            return "Unknown"

    def predict(self, payload: dict) -> dict:
        """Validate input features and return predicted wine quality and probabilities."""
        try:
            row = []
            for col in self.feature_columns:
                if col not in payload:
                    raise ValueError(f"Missing required feature: '{col}'")
                row.append(float(payload[col]))

            input_df = pd.DataFrame([row], columns=self.feature_columns)
            prediction = int(self.model.predict(input_df)[0])
            proba_values = self.model.predict_proba(input_df)[0]

            probabilities = [
                {"quality": int(cls), "probability": float(prob)}
                for cls, prob in zip(self.model.classes_, proba_values)
            ]

            return {
                "prediction": prediction,
                "tier": self.classify_tier(prediction),
                "probabilities": probabilities,
            }
        except Exception as exc:
            print(f"[Error - predict]: {exc}")
            raise


class VinoRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler delegating requests to VinoPredictService."""

    service: VinoPredictService | None = None

    def _send_json(self, status_code: int, payload: dict) -> None:
        """Serialize a dictionary as JSON and send the HTTP response."""
        try:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            print(f"[Error - _send_json]: {exc}")

    def do_GET(self) -> None:
        """Serve the HTML frontend and model metadata API."""
        try:
            if self.service is None:
                raise RuntimeError("VinoPredictService is not initialized.")

            if self.path == "/":
                html = self.service.get_index_html()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif self.path == "/api/info":
                self._send_json(200, self.service.get_model_info())
            elif self.path == "/api/heatmap":
                img = self.service.get_heatmap_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(img)))
                self.end_headers()
                self.wfile.write(img)
            else:
                self._send_json(404, {"error": "Endpoint not found."})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def do_POST(self) -> None:
        """Handle prediction requests at /api/predict."""
        try:
            if self.service is None:
                raise RuntimeError("VinoPredictService is not initialized.")

            if self.path != "/api/predict":
                self._send_json(404, {"error": "Endpoint not found."})
                return

            content_length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(content_length)
            payload = json.loads(raw_body.decode("utf-8"))
            result = self.service.predict(payload)
            self._send_json(200, result)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


class VinoPredictWebApp:
    """Web application runner for the VinoPredict frontend."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8000) -> None:
        """Configure server host, port, and backing prediction service."""
        try:
            self.host = host
            self.port = port
            self.service = VinoPredictService()
            VinoRequestHandler.service = self.service
            self.server = HTTPServer((self.host, self.port), VinoRequestHandler)
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize VinoPredictWebApp: {exc}") from exc

    def run(self) -> None:
        """Start the HTTP server."""
        try:
            print(f"VinoPredict frontend running at http://{self.host}:{self.port}")
            self.server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down VinoPredict server...")
        except Exception as exc:
            print(f"[Error - run]: {exc}")
            raise
        finally:
            self.server.server_close()


class VinoPredictWSGI:
    """OOP WSGI application adapter so `gunicorn app:app` can serve VinoPredict."""

    def __init__(self) -> None:
        """Initialize the backing VinoPredictService."""
        try:
            self.service = VinoPredictService()
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize VinoPredictWSGI: {exc}") from exc

    @staticmethod
    def _respond(start_response, status: str, content_type: str, body: bytes) -> list[bytes]:
        """Build WSGI headers and return the response body."""
        try:
            headers = [
                ("Content-Type", content_type),
                ("Content-Length", str(len(body))),
            ]
            start_response(status, headers)
            return [body]
        except Exception as exc:
            print(f"[Error - _respond]: {exc}")
            raise

    def __call__(self, environ: dict, start_response) -> list[bytes]:
        """Handle incoming WSGI requests for /, /api/info, /api/heatmap, and /api/predict."""
        try:
            method = environ.get("REQUEST_METHOD", "GET").upper()
            path = environ.get("PATH_INFO", "/")

            if method == "GET":
                if path == "/":
                    return self._respond(
                        start_response,
                        "200 OK",
                        "text/html; charset=utf-8",
                        self.service.get_index_html(),
                    )
                if path == "/api/info":
                    body = json.dumps(self.service.get_model_info()).encode("utf-8")
                    return self._respond(start_response, "200 OK", "application/json; charset=utf-8", body)
                if path == "/api/heatmap":
                    return self._respond(
                        start_response,
                        "200 OK",
                        "image/png",
                        self.service.get_heatmap_bytes(),
                    )
                body = json.dumps({"error": "Endpoint not found."}).encode("utf-8")
                return self._respond(start_response, "404 Not Found", "application/json; charset=utf-8", body)

            if method == "POST" and path == "/api/predict":
                content_length = int(environ.get("CONTENT_LENGTH") or 0)
                raw_body = environ["wsgi.input"].read(content_length)
                payload = json.loads(raw_body.decode("utf-8"))
                result = self.service.predict(payload)
                body = json.dumps(result).encode("utf-8")
                return self._respond(start_response, "200 OK", "application/json; charset=utf-8", body)

            body = json.dumps({"error": "Endpoint not found."}).encode("utf-8")
            return self._respond(start_response, "404 Not Found", "application/json; charset=utf-8", body)
        except ValueError as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            return self._respond(start_response, "400 Bad Request", "application/json; charset=utf-8", body)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            return self._respond(
                start_response, "500 Internal Server Error", "application/json; charset=utf-8", body
            )


app = VinoPredictWSGI()


if __name__ == "__main__":
    try:
        port = int(os.environ.get("PORT", 8000))
        web_app = VinoPredictWebApp(host="0.0.0.0", port=port)
        web_app.run()
    except Exception as error:
        print(f"Failed to start VinoPredictWebApp: {error}")
