"""Unit tests for MemMachineClient class (v2 API)."""

import json
import logging
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, patch
from uuid import UUID

import pytest
import requests
from memmachine_common.api import MemoryType

from memmachine_client import MemMachineClient, Memory, Project

EPISODE_UID = "550e8400-e29b-41d4-a716-446655440001"

READINESS_BODY = {
    "status": "unhealthy",
    "service": "memmachine",
    "version": "test",
    "stores": [
        {"name": "qdrant", "kind": "qdrant", "status": "unreachable", "required": True}
    ],
}


class LocalServer:
    """An HTTP server on localhost that answers each path from a script.

    The client's real session, adapters, and retry policy handle the
    requests, so tests can count how many requests a call makes.
    """

    def __init__(self) -> None:
        self.answers: dict[str, list[tuple[int, bytes]]] = {}
        self.headers: dict[str, str] = {}
        self.requests: list[tuple[str, dict[str, str]]] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                server.requests.append((self.path, dict(self.headers)))
                answers = server.answers[self.path]
                # The last answer repeats once the earlier ones are used up.
                status, body = answers.pop(0) if len(answers) > 1 else answers[0]
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for name, value in server.headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

        self.http_server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = self.http_server.server_address[:2]
        self.url = f"http://{host!s}:{port}"

    def answer(self, path: str, *answers: tuple[int, object]) -> None:
        self.answers[path] = [
            (status, json.dumps(body).encode()) for status, body in answers
        ]

    def paths(self) -> list[str]:
        return [path for path, _ in self.requests]


@pytest.fixture
def local_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[LocalServer]:
    # requests would otherwise send these requests through a proxy set in the
    # environment or, on Windows, the registry; NO_PROXY bypasses both.
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    server = LocalServer()
    threading.Thread(target=server.http_server.serve_forever, daemon=True).start()
    yield server
    server.http_server.shutdown()
    server.http_server.server_close()


class TestMemMachineClient:
    """Test cases for MemMachineClient."""

    def test_init_default_values(self):
        """Test client initialization with default values."""
        client = MemMachineClient(base_url="http://localhost:8080")

        assert client.api_key is None
        assert client.base_url == "http://localhost:8080"
        assert client.timeout == 30
        assert client.max_retries == 3
        assert client._session is not None

    def test_init_custom_values(self):
        """Test client initialization with custom values."""
        client = MemMachineClient(
            api_key="test_key",
            base_url="http://test:9000",
            timeout=60,
            max_retries=5,
        )

        assert client.api_key == "test_key"
        assert client.base_url == "http://test:9000"
        assert client.timeout == 60
        assert client.max_retries == 5
        assert "Authorization" in client._session.headers
        assert client._session.headers["Authorization"] == "Bearer test_key"

    def test_init_base_url_trailing_slash(self):
        """Test that trailing slashes are removed from base_url."""
        client = MemMachineClient(base_url="http://localhost:8080/")
        assert client.base_url == "http://localhost:8080"

    def test_init_missing_base_url_raises_error(self):
        """Test that missing base_url raises ValueError."""
        with pytest.raises(ValueError, match="base_url is required"):
            MemMachineClient()

    def test_project_memory_creation(self):
        """Test creating a Memory instance from a Project."""
        client = MemMachineClient(base_url="http://localhost:8080")
        # Mock project creation
        with patch.object(client, "_session") as mock_session:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.raise_for_status = Mock()
            mock_response.json.return_value = {
                "org_id": "test_org",
                "project_id": "test_project",
                "description": "",
                "config": {"embedder": "", "reranker": ""},
                "live": True,
            }
            mock_session.post.return_value = mock_response

            project = client.create_project(
                org_id="test_org",
                project_id="test_project",
            )

            memory = project.memory(
                metadata={
                    "group_id": "test_group",
                    "agent_id": "test_agent",
                    "user_id": "test_user",
                    "session_id": "test_session",
                }
            )

            assert isinstance(memory, Memory)
            assert memory.client == client
            assert memory.org_id == "test_org"
            assert memory.project_id == "test_project"
            assert memory.metadata.get("group_id") == "test_group"
            assert memory.metadata.get("agent_id") == "test_agent"
            assert memory.metadata.get("user_id") == "test_user"
            assert memory.metadata.get("session_id") == "test_session"

    def test_project_memory_creation_with_lists(self):
        """Test creating Memory with list IDs from Project."""
        client = MemMachineClient(base_url="http://localhost:8080")
        # Mock project creation
        with patch.object(client, "_session") as mock_session:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.raise_for_status = Mock()
            mock_response.json.return_value = {
                "org_id": "test_org",
                "project_id": "test_project",
                "description": "",
                "config": {"embedder": "", "reranker": ""},
                "live": True,
            }
            mock_session.post.return_value = mock_response

            project = client.create_project(
                org_id="test_org",
                project_id="test_project",
            )

            memory = project.memory(
                metadata={
                    "group_id": "test_group",
                    "agent_id": "agent1",
                    "user_id": "user1",
                }
            )

            assert memory.org_id == "test_org"
            assert memory.project_id == "test_project"
            assert memory.metadata.get("agent_id") == "agent1"
            assert memory.metadata.get("user_id") == "user1"

    def test_project_memory_creation_without_optional_params(self):
        """Test creating Memory with only required params from Project."""
        client = MemMachineClient(base_url="http://localhost:8080")
        # Mock project creation
        with patch.object(client, "_session") as mock_session:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.raise_for_status = Mock()
            mock_response.json.return_value = {
                "org_id": "test_org",
                "project_id": "test_project",
                "description": "",
                "config": {"embedder": "", "reranker": ""},
                "live": True,
            }
            mock_session.post.return_value = mock_response

            project = client.create_project(
                org_id="test_org",
                project_id="test_project",
            )

            memory = project.memory()

            assert memory.org_id == "test_org"
            assert memory.project_id == "test_project"
            assert memory.metadata.get("group_id") is None
            assert memory.metadata.get("agent_id") is None
            assert memory.metadata.get("user_id") is None

    def test_create_project_success(self):
        """Test successful project creation."""
        client = MemMachineClient(base_url="http://localhost:8080")
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status = Mock()
        # Mock the JSON response to return a dictionary with the expected fields
        mock_response.json.return_value = {
            "org_id": "test_org",
            "project_id": "test_project",
            "description": "Test project",
            "config": {
                "embedder": "default",
                "reranker": "default",
            },
            "live": True,
        }
        with patch.object(
            client._session, "post", return_value=mock_response
        ) as mock_post:
            result = client.create_project(
                org_id="test_org",
                project_id="test_project",
                description="Test project",
                embedder="default",
                reranker="default",
            )

            assert isinstance(result, Project)
            assert result.org_id == "test_org"
            assert result.project_id == "test_project"
            assert result.description == "Test project"
            mock_post.assert_called_once()
            call_args = mock_post.call_args
            assert "/api/v2/projects" in call_args[0][0]
            assert call_args[1]["json"]["org_id"] == "test_org"
            assert call_args[1]["json"]["project_id"] == "test_project"
            assert call_args[1]["json"]["description"] == "Test project"
            assert call_args[1]["json"]["config"]["embedder"] == "default"
            assert call_args[1]["json"]["config"]["reranker"] == "default"

    def test_create_project_failure(self):
        """Test project creation failure."""
        client = MemMachineClient(base_url="http://localhost:8080")
        with (
            patch.object(
                client._session,
                "post",
                side_effect=requests.RequestException("Connection failed"),
            ),
            pytest.raises(requests.RequestException),
        ):
            client.create_project(
                org_id="test_org",
                project_id="test_project",
            )

    def test_create_project_event_backend_reaches_wire(self):
        """The event backend selector reaches the wire, naming no stores."""
        client = MemMachineClient(base_url="http://localhost:8080")
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status = Mock()
        mock_response.json.return_value = {
            "org_id": "test_org",
            "project_id": "test_project",
            "description": "",
            "config": {
                "backend": "event",
                "embedder": "",
                "reranker": "default",
            },
            "live": True,
        }
        with patch.object(
            client._session, "post", return_value=mock_response
        ) as mock_post:
            client.create_project(
                org_id="test_org",
                project_id="test_project",
                backend="event",
            )
            cfg = mock_post.call_args[1]["json"]["config"]
            assert cfg["backend"] == "event"
            assert "vector_store" not in cfg
            assert "segment_store" not in cfg

    def test_get_project_404_raises_http_error(self):
        """Test missing project preserves HTTPError semantics."""
        client = MemMachineClient(base_url="http://localhost:8080")
        mock_response = Mock()
        mock_response.status_code = 404
        http_error = requests.HTTPError(response=mock_response)
        mock_response.raise_for_status.side_effect = http_error

        with (
            patch.object(client, "request", return_value=mock_response),
            pytest.raises(requests.HTTPError) as exc_info,
        ):
            client.get_project(org_id="test_org", project_id="missing_project")

        assert exc_info.value is http_error
        assert exc_info.value.response.status_code == 404

    def test_refreshing_a_listed_pending_project_that_became_live_marks_it_live(self):
        """A refresh reads live from projects/get."""
        client = MemMachineClient(base_url="http://localhost:8080")
        project = Project(
            client=client, org_id="test_org", project_id="test_project", live=False
        )
        mock_response = Mock()
        mock_response.raise_for_status = Mock()
        mock_response.json.return_value = {
            "org_id": "test_org",
            "project_id": "test_project",
            "description": "described",
            "config": {"embedder": "", "reranker": ""},
            "live": True,
        }

        with patch.object(client, "request", return_value=mock_response):
            project.refresh()

        assert project.live is True
        assert project.description == "described"

    def test_get_project_returns_a_pending_project_as_not_live(self):
        """projects/get returns a pending project, and refresh reads its live."""
        client = MemMachineClient(base_url="http://localhost:8080")
        mock_response = Mock()
        mock_response.raise_for_status = Mock()
        mock_response.json.return_value = {
            "org_id": "test_org",
            "project_id": "test_project",
            "description": "",
            "config": {"embedder": "", "reranker": ""},
            "live": False,
        }

        with patch.object(client, "request", return_value=mock_response):
            project = client.get_project(org_id="test_org", project_id="test_project")
            assert project.live is False
            project.live = True
            project.refresh()

        assert project.live is False

    def test_get_or_create_project_creates_after_get_404(self):
        """Test missing project is created by get_or_create_project."""
        client = MemMachineClient(base_url="http://localhost:8080")
        get_response = Mock()
        get_response.status_code = 404
        get_response.raise_for_status.side_effect = requests.HTTPError(
            response=get_response
        )

        create_response = Mock()
        create_response.status_code = 200
        create_response.raise_for_status = Mock()
        create_response.json.return_value = {
            "org_id": "test_org",
            "project_id": "new_project",
            "description": "Created project",
            "config": {"embedder": "", "reranker": ""},
            "live": True,
        }

        with (
            patch.object(client, "request", return_value=get_response) as mock_request,
            patch.object(
                client._session, "post", return_value=create_response
            ) as mock_post,
        ):
            project = client.get_or_create_project(
                org_id="test_org",
                project_id="new_project",
                description="Created project",
            )

        assert project.org_id == "test_org"
        assert project.project_id == "new_project"
        assert project.description == "Created project"
        mock_request.assert_called_once()
        mock_post.assert_called_once()

    @patch("requests.Session.get")
    def test_health_check_success(self, mock_get):
        """Test successful health check."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"status": "healthy"}
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response

        client = MemMachineClient(base_url="http://localhost:8080")
        result = client.health_check()

        assert result == {"status": "healthy"}
        mock_get.assert_called_once()
        assert mock_get.call_args[0][0] == "http://localhost:8080/api/v2/ready"

    @patch("requests.Session.get")
    def test_health_check_failure(self, mock_get):
        """Test health check failure."""
        mock_get.side_effect = requests.RequestException("Connection failed")

        client = MemMachineClient(base_url="http://localhost:8080")

        with pytest.raises(requests.RequestException):
            client.health_check()

    def test_health_check_503_raises_with_body_after_one_request(self, local_server):
        """A 503 from /ready is not retried, and the error carries its body."""
        local_server.answer("/api/v2/ready", (503, READINESS_BODY))
        client = MemMachineClient(api_key="test_key", base_url=local_server.url)

        with pytest.raises(requests.HTTPError) as exc_info:
            client.health_check()

        assert exc_info.value.response.status_code == 503
        assert exc_info.value.response.json() == READINESS_BODY
        assert local_server.paths() == ["/api/v2/ready"]
        assert local_server.requests[0][1]["Authorization"] == "Bearer test_key"

    def test_health_check_does_not_retry_503_with_retry_after(self, local_server):
        """A Retry-After header, as a proxy may add, does not make 503 retried."""
        local_server.answer("/api/v2/ready", (503, READINESS_BODY))
        local_server.headers["Retry-After"] = "1"
        client = MemMachineClient(base_url=local_server.url)

        with pytest.raises(requests.HTTPError) as exc_info:
            client.health_check()

        assert exc_info.value.response.json() == READINESS_BODY
        assert local_server.paths() == ["/api/v2/ready"]

    def test_health_check_does_not_retry_503_under_a_normalized_base_url(
        self, local_server
    ):
        """The health check's adapter matches the URL requests actually sends."""
        local_server.answer("/mem%20machine/api/v2/ready", (503, READINESS_BODY))
        client = MemMachineClient(
            base_url=f"{local_server.url}/mem machine", max_retries=1
        )

        with pytest.raises(requests.HTTPError) as exc_info:
            client.health_check()

        assert exc_info.value.response.json() == READINESS_BODY
        assert local_server.paths() == ["/mem%20machine/api/v2/ready"]

    def test_health_check_honours_max_retries(self, local_server):
        """The health check retries a retried status max_retries times."""
        local_server.answer("/api/v2/ready", (500, {"detail": "boom"}))
        client = MemMachineClient(base_url=local_server.url, max_retries=1)

        with pytest.raises(requests.exceptions.RetryError):
            client.health_check()

        assert local_server.paths() == ["/api/v2/ready", "/api/v2/ready"]

    def test_health_check_still_retries_other_error_statuses(self, local_server):
        """Only 503 is exempt from the health check's retries."""
        local_server.answer(
            "/api/v2/ready", (500, {"detail": "boom"}), (200, {"status": "healthy"})
        )
        client = MemMachineClient(base_url=local_server.url, max_retries=1)

        assert client.health_check() == {"status": "healthy"}
        assert local_server.paths() == ["/api/v2/ready", "/api/v2/ready"]

    def test_other_methods_still_retry_503(self, local_server):
        """Other calls keep retrying a 503 up to max_retries."""
        local_server.answer("/api/v2/metrics", (503, {"detail": "unavailable"}))
        client = MemMachineClient(base_url=local_server.url, max_retries=1)

        with pytest.raises(requests.exceptions.RetryError):
            client.get_metrics()

        assert local_server.paths() == ["/api/v2/metrics", "/api/v2/metrics"]

    def test_health_check_failure_is_logged_at_debug_only(self, local_server, caplog):
        """A failed check is the caller's answer, so it logs no error."""
        local_server.answer("/api/v2/ready", (503, READINESS_BODY))
        client = MemMachineClient(base_url=local_server.url)
        caplog.set_level(logging.DEBUG, logger="memmachine_client")

        with pytest.raises(requests.HTTPError):
            client.health_check()

        assert caplog.records
        assert all(record.levelno == logging.DEBUG for record in caplog.records)

    def test_close_releases_health_check_transport(self):
        """close() closes the adapter the health check uses as well."""
        client = MemMachineClient(base_url="http://localhost:8080")
        ready_adapter = client.session.get_adapter("http://localhost:8080/api/v2/ready")
        assert ready_adapter is not client.session.get_adapter(
            "http://localhost:8080/api/v2/metrics"
        )

        with patch.object(ready_adapter, "close") as close:
            client.close()

        close.assert_called_once_with()

    def test_close(self):
        """Test closing the client."""
        client = MemMachineClient(base_url="http://localhost:8080")
        mock_session = Mock()
        client._session = mock_session

        client.close()

        mock_session.close.assert_called_once()
        assert client._closed is True

    def test_context_manager(self):
        """Test using client as context manager."""
        with MemMachineClient(base_url="http://localhost:8080") as client:
            assert isinstance(client, MemMachineClient)

        # After context exit, client should be closed
        assert client._closed is True

    def test_repr(self):
        """Test string representation."""
        client = MemMachineClient(base_url="http://test:8080")
        assert repr(client) == "MemMachineClient(base_url='http://test:8080')"

    def test_default_headers(self):
        """Test that default headers are set correctly."""
        client = MemMachineClient(base_url="http://localhost:8080")

        assert client._session.headers["Content-Type"] == "application/json"
        assert "User-Agent" in client._session.headers
        assert "MemMachineClient" in str(client._session.headers["User-Agent"])

    def test_authorization_header_with_api_key(self):
        """Test authorization header is set when API key is provided."""
        client = MemMachineClient(api_key="test_key", base_url="http://localhost:8080")
        assert client._session.headers["Authorization"] == "Bearer test_key"

    def test_authorization_header_without_api_key(self):
        """Test authorization header is not set when API key is not provided."""
        client = MemMachineClient(base_url="http://localhost:8080")
        assert "Authorization" not in client._session.headers

    def test_request_method(self):
        """Test the request method delegates to session.request."""
        client = MemMachineClient(base_url="http://localhost:8080")
        mock_response = Mock()
        with patch.object(
            client._session, "request", return_value=mock_response
        ) as mock_request:
            result = client.request("GET", "http://example.com", json={"key": "value"})

            assert result == mock_response
            mock_request.assert_called_once_with(
                "GET", "http://example.com", timeout=30, json={"key": "value"}
            )

    def test_list_projects_success(self):
        """Test listing projects calls the correct endpoint and returns Project objects."""
        client = MemMachineClient(base_url="http://localhost:8080")
        mock_response = Mock()
        mock_response.raise_for_status = Mock()
        mock_response.json.return_value = [
            {"org_id": "org1", "project_id": "proj1", "live": True},
            {"org_id": "org1", "project_id": "proj2", "live": True},
        ]
        with patch.object(
            client, "request", return_value=mock_response
        ) as mock_request:
            result = client.list_projects("org1")

            assert isinstance(result, list)
            assert len(result) == 2
            assert all(isinstance(p, Project) for p in result)
            assert result[0].org_id == "org1"
            assert result[0].project_id == "proj1"
            assert result[1].org_id == "org1"
            assert result[1].project_id == "proj2"
            mock_request.assert_called_once()
            assert mock_request.call_args[0][0] == "POST"
            assert "/api/v2/projects/list" in mock_request.call_args[0][1]
            assert mock_request.call_args.kwargs["json"] == {"org_id": "org1"}

    def test_list_projects_reports_whether_each_project_is_live(self):
        """A listed project carries whether it is live; a pending one is not."""
        client = MemMachineClient(base_url="http://localhost:8080")
        mock_response = Mock()
        mock_response.raise_for_status = Mock()
        mock_response.json.return_value = [
            {"org_id": "org1", "project_id": "live", "live": True},
            {"org_id": "org1", "project_id": "pending", "live": False},
        ]
        with patch.object(client, "request", return_value=mock_response):
            result = client.list_projects("org1")

        assert [(p.project_id, p.live) for p in result] == [
            ("live", True),
            ("pending", False),
        ]

    def test_get_metrics_success(self):
        """Test successful metrics retrieval."""
        client = MemMachineClient(base_url="http://localhost:8080")
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status = Mock()
        mock_response.text = "# HELP memmachine_requests_total Total requests\n# TYPE memmachine_requests_total counter\nmemmachine_requests_total 100\n"
        with patch.object(
            client._session, "get", return_value=mock_response
        ) as mock_get:
            result = client.get_metrics()

            assert isinstance(result, str)
            assert "memmachine_requests_total" in result
            mock_get.assert_called_once()
            call_args = mock_get.call_args
            assert "/api/v2/metrics" in call_args[0][0]

    def test_get_metrics_failure(self):
        """Test metrics retrieval failure."""
        client = MemMachineClient(base_url="http://localhost:8080")
        with (
            patch.object(
                client._session,
                "get",
                side_effect=requests.RequestException("Connection failed"),
            ),
            pytest.raises(requests.RequestException),
        ):
            client.get_metrics()


class TestMemory:
    def test_list_memories_calls_list_endpoint_and_parses(self):
        """Test Memory.list() hits /memories/list and parses ListResult content."""
        client = MemMachineClient(base_url="http://localhost:8080")
        memory = Memory(
            client=client, org_id="org1", project_id="proj1", metadata={"user_id": "u1"}
        )

        mock_response = Mock()
        mock_response.raise_for_status = Mock()
        mock_response.json.return_value = {
            "status": 0,
            "content": {
                "episodic_memory": [
                    {
                        "uid": EPISODE_UID,
                        "content": "hello",
                        "session_key": "org1/proj1",
                        "created_at": "2025-01-01T00:00:00Z",
                        "producer_id": "u1",
                        "producer_role": "user",
                        "produced_for_id": None,
                        "episode_type": "message",
                        "content_type": "string",
                        "filterable_metadata": None,
                        "metadata": None,
                    }
                ],
                "semantic_memory": [],
            },
        }
        with patch.object(
            client, "request", return_value=mock_response
        ) as mock_request:
            result = memory.list(
                memory_type=MemoryType.Episodic,
                page_size=10,
                page_num=0,
            )

            mock_request.assert_called_once()
            assert mock_request.call_args[0][0] == "POST"
            assert "/api/v2/memories/list" in mock_request.call_args[0][1]
            sent = mock_request.call_args[1]["json"]
            assert sent["org_id"] == "org1"
            assert sent["project_id"] == "proj1"
            assert sent["page_size"] == 10
            assert sent["page_num"] == 0
            assert sent["type"] in (MemoryType.Episodic.value, "episodic")
            # Built-in filters should include user_id when present
            assert "metadata.user_id='u1'" in sent.get("filter", "")

            from memmachine_common.api.spec import ListResult

            assert isinstance(result, ListResult)
            assert result.content.episodic_memory is not None
            assert result.content.episodic_memory[0].uid == UUID(EPISODE_UID)
            assert result.content.semantic_memory == []


class TestProject:
    """Test cases for Project class."""

    def test_get_episode_count_success(self):
        """Test successful episode count retrieval."""
        client = MemMachineClient(base_url="http://localhost:8080")
        project = Project(
            client=client,
            org_id="test_org",
            project_id="test_project",
        )
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status = Mock()
        mock_response.json.return_value = {"count": 42}
        with patch.object(
            client, "request", return_value=mock_response
        ) as mock_request:
            result = project.get_episode_count()

            assert result == 42
            mock_request.assert_called_once()
            call_args = mock_request.call_args
            assert call_args[0][0] == "POST"
            assert "/api/v2/projects/episode_count/get" in call_args[0][1]
            assert call_args[1]["json"]["org_id"] == "test_org"
            assert call_args[1]["json"]["project_id"] == "test_project"

    def test_get_episode_count_failure(self):
        """Test episode count retrieval failure."""
        client = MemMachineClient(base_url="http://localhost:8080")
        project = Project(
            client=client,
            org_id="test_org",
            project_id="test_project",
        )
        with (
            patch.object(
                client,
                "request",
                side_effect=requests.RequestException("Connection failed"),
            ),
            pytest.raises(requests.RequestException),
        ):
            project.get_episode_count()
