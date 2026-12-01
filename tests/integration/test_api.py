"""Integration tests for Flask API."""

import pytest

from src.web.app import create_app


@pytest.fixture
def client():
    """Create test client."""
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


class TestAPI:
    """Test suite for Flask API endpoints."""

    def test_index_route(self, client):
        """Test index route returns HTML."""
        response = client.get("/")
        assert response.status_code == 200
        assert b"<!doctype html>" in response.data.lower()

    def test_status_endpoint(self, client):
        """Test status endpoint."""
        response = client.get("/api/status")
        assert response.status_code == 200
        data = response.get_json()
        assert "running" in data
        assert isinstance(data["running"], bool)

    def test_emotions_endpoint_no_stream(self, client):
        """Test emotions endpoint without active stream."""
        response = client.get("/api/emotions")
        assert response.status_code == 200
        data = response.get_json()
        assert "results" in data
        assert isinstance(data["results"], list)

    def test_start_stream_endpoint(self, client):
        """Test start stream endpoint."""
        response = client.post(
            "/api/start", json={"camera_index": 0}, content_type="application/json"
        )
        # May fail if no camera, but should return valid response
        assert response.status_code in [200, 500]
        data = response.get_json()
        assert "status" in data or "error" in data

    @pytest.mark.parametrize("bad", ["/etc/passwd", "rtsp://10.0.0.5/x", -1, 1.5, True, None])
    def test_start_rejects_non_integer_camera_index(self, client, monkeypatch, bad):
        """camera_index goes to cv2.VideoCapture, which opens paths and URLs too."""
        import src.web.app as web_app

        created = []

        class FakeStream:
            def __init__(self, camera_index=0):
                created.append(camera_index)
                self.running = False

            def start(self):
                self.running = True

            def stop(self):
                self.running = False

        monkeypatch.setattr(web_app, "VideoStream", FakeStream)
        monkeypatch.setattr(web_app, "video_stream", None)

        response = client.post("/api/start", json={"camera_index": bad})

        assert response.status_code == 400
        assert "error" in response.get_json()
        assert created == []

    def test_start_rejects_non_object_json(self, client, monkeypatch):
        """A JSON list used to raise AttributeError and return an HTML 500."""
        import src.web.app as web_app

        monkeypatch.setattr(web_app, "video_stream", None)
        response = client.post("/api/start", json=[1])

        assert response.status_code == 400
        assert "error" in response.get_json()

    def test_start_rejects_malformed_json_without_touching_the_stream(self, client, monkeypatch):
        """Malformed JSON must 400, not stop the running stream and open camera 0."""
        import src.web.app as web_app

        class RunningStream:
            stopped = False

            def stop(self):
                self.stopped = True

        running = RunningStream()
        created = []
        monkeypatch.setattr(web_app, "video_stream", running)
        monkeypatch.setattr(web_app, "VideoStream", lambda index: created.append(index))

        response = client.post(
            "/api/start", data='{"camera_index":', content_type="application/json"
        )

        assert response.status_code == 400
        assert "error" in response.get_json()
        assert running.stopped is False
        assert created == []

    def test_start_accepts_integer_camera_index(self, client, monkeypatch):
        import src.web.app as web_app

        created = []

        class FakeStream:
            def __init__(self, camera_index=0):
                created.append(camera_index)
                self.running = False

            def start(self):
                self.running = True

            def stop(self):
                self.running = False

        monkeypatch.setattr(web_app, "VideoStream", FakeStream)
        monkeypatch.setattr(web_app, "video_stream", None)

        response = client.post("/api/start", json={"camera_index": 2})

        assert response.status_code == 200
        assert created == [2]

    def test_stop_stream_endpoint(self, client):
        """Test stop stream endpoint."""
        response = client.post("/api/stop")
        assert response.status_code == 200
        data = response.get_json()
        assert data["status"] == "stopped"

    def test_404_fallback_to_index(self, client):
        """Test 404 routes fallback to index for SPA."""
        response = client.get("/some/random/path")
        assert response.status_code == 200
        assert b"<!doctype html>" in response.data.lower()
