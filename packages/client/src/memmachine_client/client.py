"""Client utilities for interacting with the MemMachine HTTP API."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from contextlib import suppress
from types import TracebackType
from typing import IO, TYPE_CHECKING, Any, Literal, NoReturn, TypedDict

import requests
from memmachine_common.api.spec import (
    CreateProjectSpec,
    GetProjectSpec,
    ProjectConfig,
    ProjectResponse,
)
from requests.adapters import HTTPAdapter
from requests.auth import AuthBase
from requests.cookies import RequestsCookieJar
from requests.models import PreparedRequest, Response
from typing_extensions import Self, Unpack
from urllib3.util.retry import Retry

from .project import Project

if TYPE_CHECKING:
    from .config import Config

logger = logging.getLogger(__name__)


class MemMachineClient:
    """
    Main client class for interacting with MemMachine memory system.

    This client provides a high-level interface for managing episodic and profile
    memory. It handles authentication and provides convenient methods for memory operations.

    Example:
        ```python
        from memmachine_client import MemMachineClient

        # Initialize client
        client = MemMachineClient(
            api_key="your_api_key",
            base_url="http://localhost:8080"
        )

        # Create a project; it must exist before memories are added to it
        project = client.create_project(
            org_id="my_org",
            project_id="my_project",
            description="My project description"
        )
        # Or if you know the project already exists
        # project = client.get_project(org_id="my_org", project_id="my_project")

        # Create a memory instance from project
        memory = project.memory(
            metadata={
                "user_id": "user123",
                "agent_id": "my_agent",
                "group_id": "my_group",
                "session_id": "session456"
            }
        )

        # Add memory (role defaults to "user")
        memory.add("I like pizza")

        # Add assistant response
        memory.add("I understand you like pizza", role="assistant")

        # Search memories
        results = memory.search("What do I like to eat?")
        ```

    """

    class ExtraOptions(TypedDict, total=False):
        """Extra options for the MemMachineClient."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int = 30,
        max_retries: int = 3,
        **kwargs: ExtraOptions,
    ) -> None:
        """
        Initialize the MemMachine client.

        Args:
            api_key: API key for authentication (optional for local development)
            base_url: Base URL of the MemMachine server (required).
                     Should be provided explicitly or via MEMORY_BACKEND_URL environment variable.
            timeout: Request timeout in seconds
            max_retries: Maximum number of retries for failed requests
            **kwargs: Additional configuration options

        Raises:
            ValueError: If base_url is not provided

        """
        self.api_key = api_key
        self._extra_options = kwargs
        # base_url is required
        if base_url is None:
            raise ValueError(
                "base_url is required. Please provide it explicitly or set MEMORY_BACKEND_URL environment variable.",
            )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._closed = False

        # Setup session with retry strategy
        self._session = requests.Session()
        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self._session.mount("http://", adapter)
        self._session.mount("https://", adapter)
        # /ready answers 503 with a body naming each store and its status;
        # retrying it would discard the body behind a RetryError. A session
        # sends each URL through the adapter on its longest matching prefix,
        # so the health check keeps the session's headers and every other
        # retry, and close() closes this adapter too. urllib3 retries a 503
        # that carries Retry-After, as a proxy may add, whatever the forcelist
        # says, so this adapter ignores that header; a retried 429 then waits
        # the backoff instead.
        # requests matches adapters against the prepared URL, so the prefix is
        # that form. A base URL that cannot be prepared fails every request,
        # so that error is left to surface when a request is made.
        self._ready_url = f"{self.base_url}/api/v2/ready"
        with suppress(requests.RequestException):
            self._ready_url = (
                requests.Request("GET", self._ready_url).prepare().url
                or self._ready_url
            )
        self._session.mount(
            self._ready_url,
            HTTPAdapter(
                max_retries=retry_strategy.new(
                    status_forcelist=[429, 500, 502, 504],
                    respect_retry_after_header=False,
                )
            ),
        )

        # Set default headers
        self._session.headers.update(
            {
                "Content-Type": "application/json",
                "User-Agent": "MemMachineClient/1.0.0",
            },
        )

        if api_key:
            self._session.headers["Authorization"] = f"Bearer {api_key}"

    class RequestExtraOptions(TypedDict, total=False):
        """Extra options for the HTTP request."""

        params: Mapping[str, str] | Sequence[tuple[str, str]] | None
        data: Iterable[bytes] | str | bytes | IO[Any] | Mapping[Any, Any] | None
        json: Any
        headers: Mapping[str, str | bytes | None] | None
        cookies: RequestsCookieJar | MutableMapping[str, str] | None
        files: Mapping[str, Any] | Iterable[tuple[str, Any]] | None
        auth: (
            tuple[str, str]
            | AuthBase
            | Callable[[PreparedRequest], PreparedRequest]
            | None
        )
        allow_redirects: bool
        proxies: MutableMapping[str, str] | None
        hooks: (
            Mapping[
                str, Iterable[Callable[[Response], Any]] | Callable[[Response], Any]
            ]
            | None
        )
        stream: bool | None
        verify: bool | str | None
        cert: str | tuple[str, str] | None

    def request(
        self,
        method: str,
        url: str,
        timeout: int | None = None,
        **kwargs: Unpack[RequestExtraOptions],
    ) -> requests.Response:
        """
        Make an HTTP request using the client's session.

        Args:
            method: HTTP method (GET, POST, etc.)
            url: Request URL
            timeout: Request timeout in seconds (uses client default if not provided)
            **kwargs: Additional arguments passed to requests.Session.request()

        Returns:
            Response object from the request

        Raises:
            requests.RequestException: If the request fails

        """
        request_timeout = timeout if timeout is not None else self.timeout
        return self._session.request(method, url, timeout=request_timeout, **kwargs)

    def create_project(
        self,
        org_id: str,
        project_id: str,
        description: str = "",
        embedder: str = "",
        reranker: str = "",
        backend: Literal["declarative", "event"] | None = None,
        vector_graph_store: str = "",
        timeout: int | None = None,
    ) -> Project:
        """
        Create a new project in MemMachine.

        Args:
            org_id: Organization identifier (required)
            project_id: Project identifier (required)
            description: Optional description for the project (default: "")
            embedder: Embedder model name to use (default: "").
                     Use "" to let server use its configured defaults, or specify a model name like "default".
                     Declarative backend only: an event-backed project uses the
                     server's event memory embedder.
            reranker: Reranker model name to use (default: "").
                     Use "" to let server use its configured defaults, or specify a model name like "default".
            backend: Long-term-memory backend selector. ``None`` (default)
                lets the server pick its configured default. Set to ``"event"``
                for the VectorStore + SegmentStore event backend or
                ``"declarative"`` for the legacy VectorGraphStore backend.
                An event-backed project uses the server's event memory: its
                vector store, segment store, and embedder.
            vector_graph_store: VectorGraphStore resource id (declarative
                backend only). Use ``""`` to let the server pick its default.
            timeout: Request timeout in seconds (uses client default if not provided)

        Returns:
            Project instance representing the created project

        Raises:
            requests.RequestException: If the request fails
            RuntimeError: If the client has been closed

        """
        if self._closed:
            raise RuntimeError("Cannot create project: client has been closed")

        url = f"{self.base_url}/api/v2/projects"
        # Use shared API Pydantic models
        spec = CreateProjectSpec(
            org_id=org_id,
            project_id=project_id,
            description=description,
            config=ProjectConfig(
                backend=backend,
                embedder=embedder,
                reranker=reranker,
                vector_graph_store=vector_graph_store,
            ),
        )
        data = spec.model_dump(exclude_none=True)

        request_timeout = timeout if timeout is not None else self.timeout
        try:
            response = self._session.post(url, json=data, timeout=request_timeout)
            response.raise_for_status()
            response_data = response.json()
            # Parse response using Pydantic model for validation
            project_response = ProjectResponse(**response_data)
        except requests.RequestException:
            logger.exception("Failed to create project %s/%s", org_id, project_id)
            raise
        else:
            logger.debug("Project created: %s/%s", org_id, project_id)
            # Use server response data which contains actual config values
            return Project(
                client=self,
                org_id=project_response.org_id,
                project_id=project_response.project_id,
                description=project_response.description,
                config=project_response.config,
                live=project_response.live,
            )

    def get_project(
        self,
        org_id: str,
        project_id: str,
        timeout: int | None = None,
    ) -> Project:
        """
        Get an existing project from MemMachine.

        Args:
            org_id: Organization identifier (required)
            project_id: Project identifier (required)
            timeout: Request timeout in seconds (uses client default if not provided)

        Returns:
            Project instance representing the project. Its `live` is False
            when the project's creation has not completed.

        Raises:
            requests.RequestException: If the request fails
            RuntimeError: If the client has been closed

        """
        if self._closed:
            raise RuntimeError("Cannot get project: client has been closed")

        self._validate_project_ids(org_id, project_id)

        url = f"{self.base_url}/api/v2/projects/get"
        spec = GetProjectSpec(org_id=org_id, project_id=project_id)
        data = spec.model_dump(exclude_none=True)

        try:
            response = self.request("POST", url, json=data, timeout=timeout)
            response.raise_for_status()
            response_data = response.json()
            # Parse response using Pydantic model for validation
            project_response = ProjectResponse(**response_data)

            return Project(
                client=self,
                org_id=project_response.org_id,
                project_id=project_response.project_id,
                description=project_response.description,
                config=project_response.config,
                live=project_response.live,
            )
        except requests.HTTPError as e:
            self._handle_get_project_http_error(e, org_id, project_id)
        except requests.RequestException:
            logger.exception("Failed to get project %s/%s", org_id, project_id)
            raise

    def _handle_get_project_http_error(
        self, error: requests.HTTPError, org_id: str, project_id: str
    ) -> NoReturn:
        """Handle HTTP errors from get_project request."""
        if error.response.status_code == 404:
            # 404 is expected when project doesn't exist - re-raise HTTPError
            # (tests expect HTTPError, not ValueError)
            raise error
        if error.response.status_code == 422:
            # Try to get detailed error message from response
            try:
                error_detail = error.response.json()
                error_msg = f"Validation error (422): {error_detail}"
            except Exception:
                error_msg = (
                    "Validation error (422): Invalid org_id or project_id format. "
                    "Ensure they don't contain '/' and are non-empty strings."
                )
            logger.error(
                "Failed to get project %s/%s: %s",
                org_id,
                project_id,
                error_msg,
                exc_info=error,
            )
            raise ValueError(error_msg) from error
        logger.error("Failed to get project %s/%s", org_id, project_id, exc_info=error)
        raise error

    def _validate_project_ids(self, org_id: str, project_id: str) -> None:
        """Validate org_id and project_id."""
        if not org_id or not isinstance(org_id, str):
            raise ValueError("org_id must be a non-empty string")
        if not project_id or not isinstance(project_id, str):
            raise ValueError("project_id must be a non-empty string")
        if "/" in org_id:
            raise ValueError("org_id cannot contain '/'")
        if "/" in project_id:
            raise ValueError("project_id cannot contain '/'")

    def _create_project_with_retry(
        self,
        org_id: str,
        project_id: str,
        description: str,
        embedder: str,
        reranker: str,
        backend: Literal["declarative", "event"] | None,
        vector_graph_store: str,
        timeout: int | None,
    ) -> Project:
        """Create the project; on a 409, fetch the project instead, which may be pending."""
        try:
            return self.create_project(
                org_id=org_id,
                project_id=project_id,
                description=description,
                embedder=embedder,
                reranker=reranker,
                backend=backend,
                vector_graph_store=vector_graph_store,
                timeout=timeout,
            )
        except requests.HTTPError as create_error:
            if create_error.response.status_code == 409:
                logger.debug(
                    "Creating project %s/%s conflicted with another request, fetching the project",
                    org_id,
                    project_id,
                )
                return self.get_project(
                    org_id=org_id, project_id=project_id, timeout=timeout
                )
            # Re-raise other HTTP errors from create
            raise

    def get_or_create_project(
        self,
        org_id: str,
        project_id: str,
        description: str = "",
        embedder: str = "",
        reranker: str = "",
        backend: Literal["declarative", "event"] | None = None,
        vector_graph_store: str = "",
        timeout: int | None = None,
    ) -> Project:
        """
        Get an existing project or create it if it doesn't exist.

        This method first attempts to get the project. If it doesn't exist (404),
        it will create the project with the provided parameters. If the creation
        conflicts with another request (409), it fetches the project, which may
        be pending: its `live` is False if its creation had not completed when
        it was fetched.

        Args:
            org_id: Organization identifier (required)
            project_id: Project identifier (required)
            description: Optional description for the project (default: "").
                        Only used if project needs to be created.
            embedder: Embedder model name to use (default: "").
                     Only used if project needs to be created.
                     Use "" to let server use its configured defaults, or specify a model name like "default".
                     Declarative backend only: an event-backed project uses the
                     server's event memory embedder.
            reranker: Reranker model name to use (default: "").
                     Only used if project needs to be created.
                     Use "" to let server use its configured defaults, or specify a model name like "default".
            backend: Long-term-memory backend selector for the project being
                created. Ignored if the project already exists. See
                :py:meth:`create_project` for accepted values.
            vector_graph_store: VectorGraphStore resource id (declarative
                backend only). Only used if project needs to be created.
            timeout: Request timeout in seconds (uses client default if not provided)

        Returns:
            Project instance representing the project (existing or newly created)

        Raises:
            requests.RequestException: If the request fails
            RuntimeError: If the client has been closed
            ValueError: If validation fails

        """
        if self._closed:
            raise RuntimeError("Cannot get or create project: client has been closed")

        self._validate_project_ids(org_id, project_id)

        # First, try to get the project
        try:
            return self.get_project(
                org_id=org_id, project_id=project_id, timeout=timeout
            )
        except requests.HTTPError as e:
            # If project doesn't exist (404), create it
            if e.response.status_code == 404:
                return self._create_project_with_retry(
                    org_id,
                    project_id,
                    description,
                    embedder,
                    reranker,
                    backend,
                    vector_graph_store,
                    timeout,
                )
            # Re-raise other HTTP errors
            raise

    def list_projects(self, org_id: str, timeout: int | None = None) -> list[Project]:
        """
        List projects in an organization.

        This calls the v2 endpoint: POST /api/v2/projects/list

        Args:
            org_id: Organization whose projects to list
            timeout: Request timeout in seconds (uses client default if not provided)

        Returns:
            A list of Project instances, pending and live. Note: These Project
            objects only contain org_id, project_id, and live from the list
            endpoint. To get full project details (description, config), call
            get_project() for each project.

        Raises:
            requests.RequestException: If the request fails
            RuntimeError: If the client has been closed

        """
        if self._closed:
            raise RuntimeError("Cannot list projects: client has been closed")

        url = f"{self.base_url}/api/v2/projects/list"
        try:
            response = self.request(
                "POST", url, json={"org_id": org_id}, timeout=timeout
            )
            response.raise_for_status()
            data = response.json()
        except requests.RequestException:
            logger.exception("Failed to list projects")
            raise

        # Server returns: list[{"org_id": str, "project_id": str, "live": bool}, ...]
        if not isinstance(data, list):
            raise TypeError(
                f"Unexpected response for list_projects: expected list, got {type(data).__name__}"
            )

        # Convert to Project objects
        projects: list[Project] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            org_id = item.get("org_id")
            project_id = item.get("project_id")
            if isinstance(org_id, str) and isinstance(project_id, str):
                # Create Project with minimal info (org_id, project_id, live)
                # Full details can be retrieved via get_project() if needed
                project = Project(
                    client=self,
                    org_id=org_id,
                    project_id=project_id,
                    description="",  # Not available from list endpoint
                    config=None,  # Will default to ProjectConfig()
                    live=item["live"],
                )
                projects.append(project)
        return projects

    def health_check(self, timeout: int | None = None) -> dict[str, Any]:
        """
        Check that the MemMachine server is ready to serve requests.

        Requests `/api/v2/ready`, which checks the databases the server's
        memory configuration uses. A required database is one that creating a
        project uses, or that an add or search uses when it names no memory
        types and its project has the default configuration. The server answers
        503 only when a required database fails, and 200 with status `degraded`
        when only an optional one does.

        The URL is fixed when the client is created: setting `base_url`
        afterwards does not move the health check to the new server.

        Args:
            timeout: Request timeout in seconds (uses client default if not provided)

        Returns:
            Dictionary containing `status` (`healthy` or `degraded`),
            `service`, `version`, and `stores`, the outcome of checking each
            database and whether it is required

        Raises:
            requests.HTTPError: If the server answers an error status. A 503
                is not retried. When the MemMachine server answered it, a
                required database does not answer, and `err.response.json()`
                gives the same dictionary as a success, with status
                `unhealthy` and the `stores` list naming the database that
                failed. A proxy in front of the server can answer 503 with
                another body, which may not be JSON.
            requests.RequestException: If the server cannot be reached, or
                keeps answering a status the client retries.

        """
        request_timeout = timeout if timeout is not None else self.timeout
        try:
            response = self._session.get(self._ready_url, timeout=request_timeout)
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            # A failed check is the answer the caller asked for, and the
            # exception carries it. Logged at error level, it would print a
            # traceback in a program that configures no logging, such as the
            # command line client.
            logger.debug("Health check failed", exc_info=True)
            raise

    def get_metrics(self, timeout: int | None = None) -> str:
        """
        Get Prometheus metrics from the MemMachine server.

        This endpoint exposes Prometheus-formatted metrics for monitoring
        and observability purposes.

        Args:
            timeout: Request timeout in seconds (uses client default if not provided)

        Returns:
            Prometheus-formatted metrics as a string

        Raises:
            requests.RequestException: If the request fails
            RuntimeError: If the client has been closed

        """
        if self._closed:
            raise RuntimeError("Cannot get metrics: client has been closed")

        request_timeout = timeout if timeout is not None else self.timeout
        try:
            response = self._session.get(
                f"{self.base_url}/api/v2/metrics",
                timeout=request_timeout,
            )
            response.raise_for_status()
        except requests.RequestException:
            logger.exception("Failed to get metrics")
            raise
        else:
            return response.text

    def config(self) -> Config:
        """
        Return a Config instance for managing server configuration.

        Returns:
            Config instance bound to this client

        """
        from .config import Config

        return Config(client=self)

    def close(self) -> None:
        """Close the client and clean up resources."""
        if self._closed:
            return

        self._closed = True

        # Close the session
        if hasattr(self, "_session"):
            self._session.close()

    def __enter__(self) -> Self:
        """Context manager entry."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Context manager exit."""
        self.close()

    def __repr__(self) -> str:
        """Return a developer-friendly string representation."""
        return f"MemMachineClient(base_url='{self.base_url}')"

    @property
    def session(self) -> requests.Session:
        """Expose the underlying requests session for advanced usage."""
        return self._session

    @property
    def closed(self) -> bool:
        """Check if the client has been closed."""
        return self._closed
