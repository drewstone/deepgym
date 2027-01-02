"""Tangle sandbox provider against a stand-in SDK (no Tangle account)."""

from __future__ import annotations

import importlib
import sys
import types
from collections.abc import Callable
from typing import Any

import pytest

from deepgym.sandboxes.protocol import SandboxTimeoutError


class _Status:
    def __init__(self, value: str) -> None:
        self.value = value


class _TangleError(Exception):
    def __init__(
        self, message: str, code: str | None = None, status: int | None = None, **details: Any
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status
        self.details = details


def _errors() -> types.ModuleType:
    module = types.ModuleType('tangle_sandbox.errors')
    module.SandboxError = _TangleError
    for name in (
        'AuthError',
        'NotFoundError',
        'QuotaError',
        'ServerError',
        'StateError',
        'TimeoutError',
        'ValidationError',
        'NetworkError',
    ):
        setattr(module, name, type(name, (_TangleError,), {}))
    return module


class _Response:
    def __init__(self, status_code: int, payload: dict[str, Any], headers: dict | None = None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.text = str(payload)
        self.reason = ''
        self.is_success = 200 <= status_code < 300

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeProcess:
    def __init__(self, output: str = 'ok', exit_code: int = 0) -> None:
        self.pid = 7
        self.output = output
        self.exit_code = exit_code
        self.killed = False

    def status(self) -> Any:
        return types.SimpleNamespace(running=False, exit_code=self.exit_code)

    def kill(self, signal: str = 'SIGTERM', *, tree: bool = False) -> None:
        self.killed = True

    def logs(self) -> list[Any]:
        return [types.SimpleNamespace(type='stdout', data=self.output, missed_bytes=None)]


class FakeProcessManager:
    def __init__(self, box: FakeBox) -> None:
        self.box = box

    def spawn(self, command: str, **kwargs: Any) -> FakeProcess:
        self.box.spawned.append((command, kwargs))
        return FakeProcess()

    def spawn_exact(self, executable: str, args: list[str], **kwargs: Any) -> FakeProcess:
        self.box.exact.append((executable, args, kwargs))
        return FakeProcess(output='')


class FakeBox:
    def __init__(self, sandbox_id: str = 'tan-1') -> None:
        self.id = sandbox_id
        self.status = _Status('running')
        self.commands: list[tuple[str, Any]] = []
        self.spawned: list[tuple[str, dict[str, Any]]] = []
        self.exact: list[tuple[str, list[str], dict[str, Any]]] = []
        self.deleted = False
        self.exec_impl: Callable[..., Any] | None = None
        self.process = FakeProcessManager(self)

    def wait_for(self, status: object, options: object = None) -> None:
        self.status = _Status('running')

    def refresh(self) -> None:
        return None

    def exec(self, command: str, options: Any = None) -> Any:
        self.commands.append((command, options))
        if self.exec_impl:
            return self.exec_impl(command, options)
        return types.SimpleNamespace(exit_code=0, stdout='ok', stderr='')

    def delete(self) -> None:
        self.deleted = True
        self.status = _Status('deleted')


class FakeClient:
    def __init__(self, box: FakeBox, created: dict[str, Any]) -> None:
        self.box = box
        self.created = created
        self.closed = False
        self.posts: list[dict[str, Any]] = []
        self.create_status = 201
        self.create_payload: dict[str, Any] = {'id': box.id}

    def fetch(self, method: str, path: str, **kwargs: Any) -> _Response:
        self.posts.append({'method': method, 'path': path, **kwargs})
        self.created.update(kwargs.get('json') or {})
        return _Response(self.create_status, self.create_payload)

    def get(self, sandbox_id: str) -> FakeBox:
        assert sandbox_id == self.box.id
        return self.box

    def close(self) -> None:
        self.closed = True


def _install(monkeypatch: pytest.MonkeyPatch, client: FakeClient) -> None:
    errors = _errors()
    sdk = types.ModuleType('tangle_sandbox')
    sdk.Sandbox = lambda timeout_ms=30000: client
    sdk.SandboxStatus = types.SimpleNamespace(RUNNING=_Status('running'))
    sdk.ExecOptions = lambda **kwargs: types.SimpleNamespace(**kwargs)
    sdk.WaitForOptions = lambda **kwargs: types.SimpleNamespace(**kwargs)
    sdk.EgressPolicy = lambda mode, allow_domains=None, **kwargs: types.SimpleNamespace(
        mode=mode, allow_domains=allow_domains
    )
    monkeypatch.setitem(sys.modules, 'tangle_sandbox', sdk)
    monkeypatch.setitem(sys.modules, 'tangle_sandbox.errors', errors)
    for name in list(sys.modules):
        if name.startswith('deepgym.sandboxes.tangle'):
            monkeypatch.delitem(sys.modules, name, raising=False)


def _open(monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> tuple[Any, FakeBox, FakeClient, dict]:
    box = FakeBox()
    created: dict[str, Any] = {}
    client = FakeClient(box, created)
    _install(monkeypatch, client)
    module = importlib.import_module('deepgym.sandboxes.tangle.sandbox')
    sandbox = module.TangleSandbox(**kwargs)
    return sandbox, box, client, created


def test_create_asks_for_an_isolated_offline_root_firecracker_sandbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox, box, client, created = _open(monkeypatch)

    assert sandbox.id == 'tan-1'
    assert sandbox.network_blocked is True
    assert created['ownerContext'] == 'isolated'
    assert created['bare'] is True
    assert created['agent'] is False
    assert created['runtime'] == 'firecracker'
    assert created['privilege'] == 'root'
    assert created['environment'] == 'universal'
    assert created['egressPolicy'] == {'mode': 'blocked'}
    assert created['maxLifetimeSeconds'] == 24 * 3600
    assert client.posts[0]['path'] == '/v1/sandboxes'
    sandbox.delete()
    assert box.deleted is True
    assert client.closed is True


def test_egress_and_internet_set_the_documented_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, _, created = _open(monkeypatch, egress=('api.example.com',))
    assert created['egressPolicy'] == {'mode': 'strict', 'allowDomains': ['api.example.com']}

    _, _, _, created = _open(monkeypatch, internet=True)
    assert created['egressPolicy'] == {'mode': 'open'}


def test_exec_runs_the_command_with_bin_sh(monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox, box, _, _ = _open(monkeypatch)

    result = sandbox.exec('echo hi', cwd='/tmp', env={'A': 'b'}, timeout=12)

    command, options = box.commands[0]
    assert command == "/bin/sh -c 'cd /tmp && echo hi'"
    assert options.cwd is None
    assert options.env == {'A': 'b'}
    assert options.timeout_ms == 12_000
    assert result.exit_code == 0
    assert result.output == 'ok'


def test_a_long_command_uses_a_background_process(monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox, box, _, _ = _open(monkeypatch)

    result = sandbox.exec('sleep 700', timeout=700)

    command, options = box.spawned[0]
    assert command == "/bin/sh -c 'sleep 700'"
    assert options['timeout_ms'] == 700_000
    assert box.commands == []
    assert result.output == 'ok'


def test_exec_timeout_from_the_sdk_is_a_sandbox_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox, box, _, _ = _open(monkeypatch)
    timeout_error = sys.modules['tangle_sandbox.errors'].TimeoutError

    def boom(command: str, options: Any) -> Any:
        raise timeout_error('timed out', code='TIMEOUT')

    box.exec_impl = boom
    with pytest.raises(SandboxTimeoutError, match='exceeded 5s'):
        sandbox.exec('sleep 9', timeout=5)


def test_upload_writes_bytes_through_a_root_command(monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox, box, _, _ = _open(monkeypatch)

    sandbox.upload(b'\x00\xff', '/opt/deepgym/judge/verifier.py')

    commands = [command for command, _ in box.commands]
    assert any('mkdir -p' in command for command in commands)
    executable, args, options = box.exact[0]
    assert executable == 'python3'
    assert args[-2:] == ['/opt/deepgym/judge/verifier.py', 'w']
    assert options['stdin'] == 'AP8='


def test_root_unavailable_retries_with_rootless(monkeypatch: pytest.MonkeyPatch) -> None:
    box = FakeBox()
    created: dict[str, Any] = {}
    client = FakeClient(box, created)
    attempts = {'n': 0}

    def fetch(method: str, path: str, **kwargs: Any) -> _Response:
        attempts['n'] += 1
        body = kwargs.get('json') or {}
        client.posts.append({'method': method, 'path': path, **kwargs})
        created.clear()
        created.update(body)
        if body.get('privilege') == 'root':
            return _Response(
                409, {'code': 'PRIVILEGE_ROOT_UNAVAILABLE', 'message': 'root is not available'}
            )
        return _Response(201, {'id': box.id})

    client.fetch = fetch  # type: ignore[method-assign]
    _install(monkeypatch, client)
    module = importlib.import_module('deepgym.sandboxes.tangle.sandbox')
    sandbox = module.TangleSandbox()

    assert attempts['n'] == 2
    assert created['privilege'] == 'rootless'
    sandbox.delete()


def test_a_failed_create_is_a_sandbox_error(monkeypatch: pytest.MonkeyPatch) -> None:
    box = FakeBox()
    client = FakeClient(box, {})
    client.create_status = 401
    client.create_payload = {'code': 'UNAUTHORIZED', 'message': 'bad key'}
    _install(monkeypatch, client)
    module = importlib.import_module('deepgym.sandboxes.tangle.sandbox')

    with pytest.raises(Exception, match='bad key'):
        module.TangleSandbox()
    assert client.closed is True


def test_delete_reports_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox, box, _, _ = _open(monkeypatch)
    error = sys.modules['tangle_sandbox.errors'].SandboxError

    def fail() -> None:
        raise error('still there')

    box.delete = fail  # type: ignore[method-assign]
    assert sandbox.delete() is False
