"""Tangle Sandbox (extra ``tangle``): Firecracker microVMs on Tangle's cloud.

Each sandbox is created isolated (no account secrets, startup scripts or Hub
authority), without a coding agent, with Firecracker, and with commands run as
root. Egress is blocked unless a session names hosts or a Harbor phase asks for
public internet. Needs TANGLE_API_KEY.

The Python SDK ``tangle-sandbox`` 0.2.1 exposes create, exec, ``process.spawn``,
delete and egress policy. It does not expose create field ``privilege``, so this
provider sends the documented ``POST /v1/sandboxes`` body through
``Sandbox.fetch``. File calls stay in the home folder, so uploads under ``/opt``
go through a root command.
"""

from __future__ import annotations

import base64
import logging
import posixpath
import shlex
import time
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import uuid4

from tangle_sandbox import EgressPolicy, ExecOptions, Sandbox, SandboxStatus, WaitForOptions
from tangle_sandbox.errors import (
    AuthError,
    NotFoundError,
    QuotaError,
    ServerError,
    StateError,
    ValidationError,
)
from tangle_sandbox.errors import SandboxError as TangleError
from tangle_sandbox.errors import TimeoutError as TangleTimeoutError

from deepgym.exceptions import IncompatibleTaskError, SandboxError
from deepgym.sandboxes import open_now
from deepgym.sandboxes.availability import provider_api
from deepgym.sandboxes.protocol import TANGLE_LIFETIME_S as LIFETIME_S
from deepgym.sandboxes.protocol import (
    TRUSTED_PATH,
    ExecResult,
    SandboxImage,
    SandboxResources,
    SandboxTimeoutError,
    stopped_error,
)
from deepgym.sandboxes.registry import resolve_image

logger = logging.getLogger(__name__)

DEFAULT_ENVIRONMENT = 'universal'
"""Tangle catalog environment used when the gym names no image. It lists docker and
firecracker runtimes (GET /v1/environments)."""

_CREATE_S = 120.0
"""How long create may take, from POST to RUNNING. Tangle's TypeScript client uses 120 s."""

_EXEC_MAX_S = 600
"""Longest ``timeout_ms`` Python ``box.exec`` waits for (Limits: stay within 600_000 ms)."""

_EXEC_DEFAULT_S = 600
"""Passed to ``box.exec`` when DeepGym gives no timeout: the SDK default is 30 s."""

_POLL_S = 0.5
"""How often a background process is asked whether it has exited."""

_CHUNK = 300_000
"""Bytes of file content per upload command, under the 1 MiB sandbox request body."""

_GONE = frozenset({'STOPPED', 'FAILED', 'EXPIRED', 'DELETED'})
"""Statuses that mean the sandbox is no longer running."""

_NEWS_S = 1
"""How long after a call failed Tangle is asked again whether the sandbox stopped."""


def _egress(egress: Sequence[str], internet: bool) -> EgressPolicy:
    """Return Tangle's egress policy: open, a strict allowlist, or blocked."""
    if internet:
        return EgressPolicy(mode='open')
    if egress:
        return EgressPolicy(mode='strict', allow_domains=list(egress))
    return EgressPolicy(mode='blocked')


def _environment(image: str | None) -> str:
    """Return the Tangle ``environment`` value for *image*.

    Firecracker runs only images pinned by ``repository@sha256`` that its hosts
    carry. A public registry image is pinned here when DeepGym can resolve it.
    """
    if not image:
        return DEFAULT_ENVIRONMENT
    if '@sha256:' in image:
        return image
    try:
        pinned, _, _ = resolve_image(image)
    except (IncompatibleTaskError, SandboxError):
        return image
    return pinned


def _resources(resources: SandboxResources) -> dict[str, int] | None:
    """Map DeepGym CPU and memory onto Tangle ``resources``, or None for the default."""
    body: dict[str, int] = {}
    if resources.cpus is not None:
        body['cpuCores'] = resources.cpus
    if resources.memory_mb is not None:
        body['memoryMB'] = resources.memory_mb
    return body or None


def _timeout_s(timeout: int | None) -> int:
    """Seconds to give Tangle ``box.exec``, within its 10 minute ceiling."""
    asked = _EXEC_DEFAULT_S if timeout is None else timeout
    return min(max(asked, 1), _EXEC_MAX_S)


class TangleSandbox:
    """A running Tangle sandbox, offline by default."""

    network_blocked = True
    lifetime_s = LIFETIME_S
    cleared: Mapping[str, str] = {}

    @provider_api('tangle')
    def __init__(
        self,
        image: str | None = None,
        egress: Sequence[str] = (),
        *,
        internet: bool = False,
        resources: SandboxResources = SandboxResources(),
    ) -> None:
        """Create the sandbox.

        Args:
            image: Registry image or Tangle environment to boot, or None for ``universal``.
            egress: Hostnames Tangle lets the sandbox reach in strict mode. Strict mode
                also reaches the sandbox's own model endpoint.
            internet: Give a Harbor phase public internet (``egressPolicy.mode`` ``open``).
            resources: CPU cores and memory in MiB, if the task asks for them.
        """
        self._image = _environment(image)
        self.network_blocked = not (internet or egress)
        self._expires_at = time.monotonic() + LIFETIME_S
        self._client = Sandbox(timeout_ms=int(_CREATE_S * 1000))
        self._box = self._create(egress, internet, resources)
        self.id = self._box.id

    def _create(self, egress: Sequence[str], internet: bool, resources: SandboxResources) -> Any:
        """POST /v1/sandboxes, wait until RUNNING, and return the instance.

        ``privilege`` is a documented create field. Python SDK 0.2.1 does not put it
        on ``CreateSandboxOptions``, so the body goes through ``Sandbox.fetch``.
        """
        # TODO: use client.create once CreateSandboxOptions includes privilege.
        policy = _egress(egress, internet)
        body: dict[str, Any] = {
            'name': f'deepgym-{uuid4().hex[:12]}',
            'ownerContext': 'isolated',
            'bare': True,
            'agent': False,
            'runtime': 'firecracker',
            'privilege': 'root',
            'environment': self._image,
            'ephemeral': True,
            'maxLifetimeSeconds': LIFETIME_S,
            'idleTimeoutSeconds': LIFETIME_S,
            'egressPolicy': {
                'mode': policy.mode,
                **({'allowDomains': policy.allow_domains} if policy.allow_domains else {}),
            },
            'metadata': {'deepgym_sandbox': uuid4().hex},
        }
        if mapped := _resources(resources):
            body['resources'] = mapped
        key = uuid4().hex
        try:
            created = self._post(body, key)
        except TangleError as exc:
            if exc.code != 'PRIVILEGE_ROOT_UNAVAILABLE':
                self._close_client()
                raise
            # Documented next step: rootless on Firecracker.
            body['privilege'] = 'rootless'
            try:
                created = self._post(body, uuid4().hex)
            except Exception:
                self._close_client()
                raise
        except Exception:
            self._close_client()
            raise
        sandbox_id = created.get('id')
        if not isinstance(sandbox_id, str) or not sandbox_id:
            self._close_client()
            raise SandboxError('Tangle create returned no sandbox id')
        box = self._client.get(sandbox_id)
        if box is None:
            self._close_client()
            raise SandboxError(f'Tangle sandbox {sandbox_id} was not found after create')
        try:
            box.wait_for(SandboxStatus.RUNNING, WaitForOptions(timeout_ms=int(_CREATE_S * 1000)))
        except Exception:
            try:
                box.delete()
            except TangleError:
                logger.warning(
                    'Failed to delete Tangle sandbox %s after a failed start', sandbox_id
                )
            self._close_client()
            raise
        return box

    def _post(self, body: dict[str, Any], key: str) -> dict[str, Any]:
        """POST /v1/sandboxes with an Idempotency-Key. Retries 503 CAPACITY_EXHAUSTED."""
        deadline = time.monotonic() + _CREATE_S
        while True:
            response = self._client.fetch(
                'POST',
                '/v1/sandboxes',
                json=body,
                headers={'Idempotency-Key': key},
                timeout=max(1.0, deadline - time.monotonic()),
            )
            if response.is_success:
                data = response.json()
                if not isinstance(data, dict):
                    raise SandboxError('Tangle create returned a non-object body')
                return data
            payload = _error_payload(response)
            code = payload.get('code')
            retry_after = _retry_after(response)
            capacity = response.status_code == 503 and code == 'CAPACITY_EXHAUSTED'
            if capacity and time.monotonic() + retry_after < deadline:
                time.sleep(retry_after)
                continue
            raise _http_error(response, payload)

    def booted_image(self) -> SandboxImage:
        """Return the environment or image asked for; Tangle reports no digest here."""
        return SandboxImage(
            self._image,
            None,
            'Tangle does not report a digest for the environment the sandbox booted',
        )

    def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: int | None = None,
    ) -> ExecResult:
        """Run *command* with ``/bin/sh -c``; output is stdout with stderr merged in.

        Raises:
            SandboxTimeoutError: If the command outruns *timeout* seconds.
            SandboxDiedError: If Tangle reports the sandbox stopped during the command.
            SandboxExpiredError: If Tangle retired it at the end of its lifetime.
        """
        # Tangle's cwd option ignores a missing directory and may not see a folder
        # outside the home directory that a root command made. cd in the shell instead.
        if cwd:
            command = f'cd {shlex.quote(cwd)} && {command}'
            cwd = None
        if timeout is None or timeout > _EXEC_MAX_S:
            return self._exec_long(command, cwd=cwd, env=env, timeout=timeout)
        return self._exec_short(command, cwd=cwd, env=env, timeout=timeout)

    def _exec_short(
        self,
        command: str,
        *,
        cwd: str | None,
        env: Mapping[str, str] | None,
        timeout: int,
    ) -> ExecResult:
        """Run *command* with ``box.exec``, whose Python wait stops at 10 minutes."""
        start = time.monotonic()
        limit = _timeout_s(timeout)
        wrapped = f'/bin/sh -c {shlex.quote(command)}'
        options = ExecOptions(
            cwd=cwd,
            env=dict(env) if env else None,
            timeout_ms=limit * 1000,
        )
        try:
            result = self._box.exec(wrapped, options)
        except TangleTimeoutError as exc:
            output = ''
            if self._stopped():
                raise stopped_error(
                    f'Tangle sandbox {self.id} stopped: {exc}', self._expires_at, output
                ) from exc
            raise SandboxTimeoutError(f'command exceeded {limit}s', output) from exc
        except (StateError, NotFoundError) as exc:
            raise stopped_error(
                f'Tangle sandbox {self.id} stopped: {exc}', self._expires_at
            ) from exc
        except TangleError:
            if self._stopped() or self._stopped_after_wait():
                raise stopped_error(f'Tangle sandbox {self.id} stopped', self._expires_at) from None
            raise
        output = result.stdout + result.stderr
        if result.exit_code != 0 and self._stopped():
            raise stopped_error(
                f'Tangle sandbox {self.id} stopped: {output}', self._expires_at, output
            )
        if result.exit_code != 0 and time.monotonic() - start >= timeout:
            raise SandboxTimeoutError(f'command exceeded {timeout}s', output)
        return ExecResult(result.exit_code, output)

    def _exec_long(
        self,
        command: str,
        *,
        cwd: str | None,
        env: Mapping[str, str] | None,
        timeout: int | None,
    ) -> ExecResult:
        """Run *command* as a background process, which Python ``box.exec`` cannot wait out.

        Tangle documents that work longer than 10 minutes belongs in a background
        process. ``box.process.spawn`` starts it; ``status`` and ``logs`` collect the
        result. A missing timeout waits until the sandbox lifetime ends.
        """
        start = time.monotonic()
        wait_s = timeout if timeout is not None else max(1, int(self._expires_at - start))
        wrapped = f'/bin/sh -c {shlex.quote(command)}'
        try:
            process = self._box.process.spawn(
                wrapped,
                cwd=cwd,
                env=dict(env) if env else None,
                timeout_ms=wait_s * 1000,
            )
        except (StateError, NotFoundError) as exc:
            raise stopped_error(
                f'Tangle sandbox {self.id} stopped: {exc}', self._expires_at
            ) from exc
        except TangleError:
            if self._stopped() or self._stopped_after_wait():
                raise stopped_error(f'Tangle sandbox {self.id} stopped', self._expires_at) from None
            raise
        deadline = start + wait_s
        try:
            while True:
                state = process.status()
                if not state.running:
                    break
                if time.monotonic() >= deadline:
                    try:
                        process.kill('SIGKILL', tree=True)
                    except TangleError:
                        logger.warning(
                            'Failed to stop timed-out Tangle process %s in sandbox %s',
                            process.pid,
                            self.id,
                        )
                    output = _process_output(process)
                    raise SandboxTimeoutError(f'command exceeded {wait_s}s', output)
                time.sleep(_POLL_S)
            output = _process_output(process)
        except TangleTimeoutError as exc:
            output = _process_output(process)
            if self._stopped():
                raise stopped_error(
                    f'Tangle sandbox {self.id} stopped: {exc}', self._expires_at, output
                ) from exc
            raise SandboxTimeoutError(f'command exceeded {wait_s}s', output) from exc
        except (StateError, NotFoundError) as exc:
            raise stopped_error(
                f'Tangle sandbox {self.id} stopped: {exc}', self._expires_at
            ) from exc
        except TangleError:
            if self._stopped() or self._stopped_after_wait():
                raise stopped_error(f'Tangle sandbox {self.id} stopped', self._expires_at) from None
            raise
        if state.exit_code != 0 and self._stopped():
            raise stopped_error(
                f'Tangle sandbox {self.id} stopped: {output}', self._expires_at, output
            )
        if timeout and state.exit_code != 0 and time.monotonic() - start >= timeout:
            raise SandboxTimeoutError(f'command exceeded {timeout}s', output)
        return ExecResult(state.exit_code, output)

    def upload(self, content: bytes, path: str) -> None:
        """Write *content* to *path* as root, creating parent directories.

        File calls stay in the home folder. DeepGym writes under ``/opt``, which
        only a root command can see, so the bytes go in through ``exec``.
        ``box.write`` is UTF-8 text, and ``box.fs.upload_data`` is a file call.
        """
        folder = shlex.quote(posixpath.dirname(path) or '/')
        quoted = shlex.quote(path)
        self.exec(f'PATH={TRUSTED_PATH} mkdir -p {folder}', cwd='/', env=self.cleared, timeout=60)
        if not content:
            ran = self.exec(f'PATH={TRUSTED_PATH} : > {quoted}', cwd='/', timeout=60)
            if ran.exit_code:
                raise SandboxError(f'Failed to upload {path}: {ran.output}')
            return
        first = True
        for offset in range(0, len(content), _CHUNK):
            chunk = base64.b64encode(content[offset : offset + _CHUNK]).decode('ascii')
            writer = (
                'import base64, pathlib, sys; '
                'p = pathlib.Path(sys.argv[1]); '
                'data = base64.b64decode(sys.stdin.read()); '
                'p.write_bytes(data) if sys.argv[2] == "w" else p.open("ab").write(data)'
            )
            mode = 'w' if first else 'a'
            ran = self._exec_stdin(
                'python3',
                ['-c', writer, path, mode],
                chunk,
                timeout=120,
            )
            if ran.exit_code:
                raise SandboxError(f'Failed to upload {path}: {ran.output}')
            first = False

    def _exec_stdin(
        self, executable: str, args: list[str], stdin: str, *, timeout: int
    ) -> ExecResult:
        """Run *executable* with *stdin*, so a large payload is not a command argument."""
        start = time.monotonic()
        try:
            process = self._box.process.spawn_exact(
                executable,
                args,
                stdin=stdin,
                timeout_ms=timeout * 1000,
            )
        except (StateError, NotFoundError) as exc:
            raise stopped_error(
                f'Tangle sandbox {self.id} stopped: {exc}', self._expires_at
            ) from exc
        except TangleError:
            if self._stopped() or self._stopped_after_wait():
                raise stopped_error(f'Tangle sandbox {self.id} stopped', self._expires_at) from None
            raise
        deadline = start + timeout
        try:
            while True:
                state = process.status()
                if not state.running:
                    break
                if time.monotonic() >= deadline:
                    try:
                        process.kill('SIGKILL', tree=True)
                    except TangleError:
                        logger.warning(
                            'Failed to stop timed-out Tangle upload in sandbox %s', self.id
                        )
                    raise SandboxTimeoutError(
                        f'command exceeded {timeout}s', _process_output(process)
                    )
                time.sleep(_POLL_S)
            output = _process_output(process)
        except (StateError, NotFoundError) as exc:
            raise stopped_error(
                f'Tangle sandbox {self.id} stopped: {exc}', self._expires_at
            ) from exc
        except TangleError:
            if self._stopped() or self._stopped_after_wait():
                raise stopped_error(f'Tangle sandbox {self.id} stopped', self._expires_at) from None
            raise
        return ExecResult(state.exit_code, output)

    def delete(self) -> bool:
        """Delete the sandbox; errors are logged.

        Returns:
            False if Tangle reported a failure.
        """
        try:
            self._box.delete()
        except NotFoundError:
            open_now.discard(self)
            self._close_client()
            return True
        except TangleError:
            logger.warning('Failed to delete Tangle sandbox %s', self.id)
            self._close_client()
            return False
        open_now.discard(self)
        self._close_client()
        return True

    def _stopped(self) -> bool:
        """Whether Tangle reports the sandbox not running; False if it can't say."""
        try:
            self._box.refresh()
        except NotFoundError:
            return True
        except TangleError:
            return False
        return self._box.status.value.upper() in _GONE

    def _stopped_after_wait(self) -> bool:
        time.sleep(_NEWS_S)
        return self._stopped()

    def _close_client(self) -> None:
        try:
            self._client.close()
        except Exception:
            logger.warning(
                'Failed to close the Tangle client for sandbox %s', getattr(self, 'id', '')
            )


def _process_output(process: Any) -> str:
    """Return stdout and stderr from a finished process, in the order Tangle kept them."""
    parts: list[str] = []
    for entry in process.logs():
        if entry.type == 'gap':
            missed = entry.missed_bytes if entry.missed_bytes is not None else 'some'
            raise SandboxError(f'Tangle dropped {missed} bytes of command output')
        if entry.type in {'stdout', 'stderr'}:
            parts.append(entry.data)
    return ''.join(parts)


def _error_payload(response: Any) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _retry_after(response: Any) -> float:
    raw = response.headers.get('Retry-After', '1')
    try:
        return min(max(float(raw), 0.0), 60.0)
    except ValueError:
        return 1.0


def _http_error(response: Any, payload: dict[str, Any]) -> TangleError:
    """Turn a failed create response into the SDK error class for its status."""
    said = payload.get('message') or payload.get('error') or response.text or response.reason
    message = str(said)
    code = payload.get('code') if isinstance(payload.get('code'), str) else None
    status = response.status_code
    if status == 401:
        return AuthError(message, code=code, status=status)
    if status == 404:
        return NotFoundError(message, code=code, status=status)
    if status == 429:
        return QuotaError(message, code=code, status=status)
    if status == 400:
        return ValidationError(message, code=code, status=status)
    if status >= 500:
        return ServerError(message, code=code, status=status)
    return TangleError(message, code=code, status=status)
