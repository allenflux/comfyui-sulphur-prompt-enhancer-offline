"""Strict stdlib-only SSRF & outbound credential-exfiltration guard."""

from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import urlsplit

_METADATA_IPS = frozenset({
    "169.254.169.254",
    "169.254.170.2",
    "100.100.100.200",
    "fd00:ec2::254",
})

_METADATA_HOSTS = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "instance-data",
    "instance-data.ec2.internal",
})

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")

_DEFAULT_ALLOWED_HTTPS_HOSTS = frozenset({
    "p0-recall-relay.inaiai.com",
})


def parse_origin(url: str) -> tuple[str, str, int]:
    parsed = urlsplit(str(url or "").strip())
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Invalid HTTP(S) URL: {url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URLs with embedded credentials are not allowed.")
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, parsed.hostname.lower().rstrip("."), port


def _is_forbidden_ip(ip_obj, *, block_private: bool = True) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    if str(ip_obj) in _METADATA_IPS:
        return True
    if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified or ip_obj.is_reserved:
        return True
    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NET:
        return True
    if block_private and (ip_obj.is_private or ip_obj.is_loopback):
        return True
    return False


def _allowed_hosts_from_env(env_names: tuple[str, ...]) -> set[str]:
    allowed: set[str] = set()
    for name in env_names:
        raw = os.environ.get(name, "").strip()
        if not raw:
            continue
        for item in raw.split(","):
            item = item.strip()
            if not item:
                continue
            if "://" in item:
                p = urlsplit(item)
                if p.hostname:
                    h = p.hostname.lower().rstrip(".")
                    allowed.add(h)
                    if p.port:
                        allowed.add(f"{h}:{p.port}")
            else:
                allowed.add(item.lower().rstrip("."))
    return allowed


def validate_remote_url(
    url: str,
    *,
    allow_env_vars: tuple[str, ...] = (),
    block_private: bool = True,
    require_allowlist: bool = False,
) -> str:
    cleaned = str(url or "").strip()
    scheme, host, port = parse_origin(cleaned)
    host_port = f"{host}:{port}"
    allowed = _allowed_hosts_from_env(allow_env_vars)
    if host in allowed or host_port in allowed:
        return cleaned
    if not require_allowlist and scheme == "https" and host in _DEFAULT_ALLOWED_HTTPS_HOSTS:
        return cleaned
    if require_allowlist:
        envs = ", ".join(allow_env_vars) if allow_env_vars else "server allowlist"
        raise ValueError(f"Target host {host!r} is not allowlisted ({envs}).")
    if host in _METADATA_HOSTS:
        raise ValueError(f"Blocked cloud metadata host: {host!r}")
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        if _is_forbidden_ip(ip_obj, block_private=block_private):
            raise ValueError(f"Blocked internal or cloud metadata IP address: {host!r}")
        return cleaned
    if block_private and (
        host == "localhost"
        or host.endswith(".localhost")
        or host.endswith(".local")
        or host.endswith(".internal")
    ):
        raise ValueError(f"Blocked internal/loopback hostname: {host!r}")
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError("Cannot validate the remote host") from exc
    if not infos:
        raise ValueError("No addresses returned for the remote host")
    for info in infos:
        addr = info[4][0].split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(addr)
        except ValueError as exc:
            raise ValueError("Invalid address returned for the remote host") from exc
        if _is_forbidden_ip(resolved_ip, block_private=block_private):
            raise ValueError(f"Blocked URL resolving to internal/metadata IP: {host!r} -> {addr}")
    return cleaned


def assert_trusted_secret_endpoint(
    url: str,
    *,
    official_hosts: tuple[str, ...] = (),
    configured_url_envs: tuple[str, ...] = (),
    allowlist_envs: tuple[str, ...] = (),
    purpose: str = "API request",
) -> str:
    """Prevent forwarding server-side credentials to untrusted workflow-supplied URLs."""
    cleaned = str(url or "").strip()
    scheme, host, port = parse_origin(cleaned)
    if host in _METADATA_HOSTS:
        raise ValueError(f"Blocked cloud metadata host for {purpose}: {host!r}")
    for env_name in configured_url_envs:
        cfg = os.environ.get(env_name, "").strip()
        if cfg and "://" in cfg:
            try:
                c_scheme, c_host, c_port = parse_origin(cfg)
                if (scheme, host, port) == (c_scheme, c_host, c_port):
                    return cleaned
            except ValueError:
                pass
    allowed = _allowed_hosts_from_env(allowlist_envs)
    if host in allowed or f"{host}:{port}" in allowed:
        return cleaned
    if scheme == "https" and (
        host in _DEFAULT_ALLOWED_HTTPS_HOSTS
        or host in {h.lower().rstrip(".") for h in official_hosts}
    ):
        return cleaned
    hints = [e for e in (*configured_url_envs, *allowlist_envs) if e]
    raise ValueError(
        f"Refusing to forward server-side credentials for {purpose} to untrusted endpoint {host!r}. "
        f"Supply an explicit per-request api_key or allowlist the host via {', '.join(hints) or 'server config'}."
    )


_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_MAX_REDIRECTS = 5


def _parse_content_length(headers) -> int | None:
    if not headers:
        return None
    raw = headers.get("Content-Length") or headers.get("content-length")
    if raw is None:
        return None
    text = str(raw).strip()
    if text.isdigit():
        return int(text)
    return None


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name, "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= minimum:
                return val
        except ValueError:
            pass
    return default


def _env_float(name: str, default: float, *, minimum: float = 0.5) -> float:
    raw = os.environ.get(name, "").strip()
    if raw:
        try:
            val = float(raw)
            if val >= minimum:
                return val
        except ValueError:
            pass
    return default


def _bounded_requests_open(
    url: str,
    *,
    method: str = "GET",
    headers: dict | None = None,
    params: dict | None = None,
    json_body=None,
    data=None,
    files=None,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    total_timeout: float = 60.0,
    allow_redirects: bool = False,
    trust_env: bool = False,
    session=None,
    validate_ssrf: bool = False,
    allow_env_vars: tuple[str, ...] = (),
    block_private: bool = True,
    require_allowlist: bool = False,
):
    import time
    from urllib.parse import urljoin
    import requests

    deadline = time.monotonic() + max(0.5, float(total_timeout))
    current_url = str(url or "").strip()
    current_method = method.upper()
    current_headers = dict(headers) if headers else {}
    current_params = params
    current_json = json_body
    current_data = data
    current_files = files
    owns_session = session is None
    sess = requests.Session() if owns_session else session
    if owns_session:
        sess.trust_env = trust_env

    try:
        hops = _MAX_REDIRECTS if allow_redirects else 0
        for hop in range(hops + 1):
            if validate_ssrf:
                current_url = validate_remote_url(
                    current_url,
                    allow_env_vars=allow_env_vars,
                    block_private=block_private,
                    require_allowlist=require_allowlist,
                )
            else:
                parse_origin(current_url)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Download exceeded total wall-clock timeout ({total_timeout}s).")
            req_timeout = (min(float(connect_timeout), remaining), min(float(read_timeout), remaining))
            resp = sess.request(
                current_method,
                current_url,
                headers=current_headers,
                params=current_params,
                json=current_json,
                data=current_data,
                files=current_files,
                timeout=req_timeout,
                stream=True,
                allow_redirects=False,
            )
            if allow_redirects and resp.status_code in _REDIRECT_STATUSES:
                loc = resp.headers.get("Location") or resp.headers.get("location")
                resp.close()
                if not loc or hop >= hops:
                    raise ValueError(f"Too many or invalid redirects for {current_url!r}.")
                next_url = urljoin(current_url, loc)
                try:
                    prev_origin = parse_origin(current_url)
                    next_origin = parse_origin(next_url)
                    if prev_origin != next_origin:
                        for hkey in list(current_headers.keys()):
                            if hkey.lower() in {"authorization", "cookie", "proxy-authorization"}:
                                current_headers.pop(hkey, None)
                except ValueError:
                    pass
                if resp.status_code == 303 or (resp.status_code in (301, 302) and current_method == "POST"):
                    current_method = "GET"
                    current_json = None
                    current_data = None
                    current_files = None
                current_params = None
                current_url = next_url
                continue
            return sess, owns_session, resp, deadline
        raise ValueError("Exceeded maximum redirects.")
    except Exception:
        if owns_session:
            try:
                sess.close()
            except Exception:
                pass
        raise


def bounded_download_bytes(
    url: str,
    *,
    method: str = "GET",
    headers: dict | None = None,
    params: dict | None = None,
    json_body=None,
    data=None,
    files=None,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    total_timeout: float = 60.0,
    max_bytes: int = 64 * 1024 * 1024,
    allow_redirects: bool = False,
    trust_env: bool = False,
    session=None,
    validate_ssrf: bool = False,
    allow_env_vars: tuple[str, ...] = (),
    block_private: bool = True,
    require_allowlist: bool = False,
    raise_for_status: bool = True,
    return_response_meta: bool = False,
):
    """Stream HTTP response into memory with strict connect/read/wall-clock timeouts and size cap."""
    import time

    max_bytes = int(max_bytes)
    sess, owns_session, resp, deadline = _bounded_requests_open(
        url,
        method=method,
        headers=headers,
        params=params,
        json_body=json_body,
        data=data,
        files=files,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        total_timeout=total_timeout,
        allow_redirects=allow_redirects,
        trust_env=trust_env,
        session=session,
        validate_ssrf=validate_ssrf,
        allow_env_vars=allow_env_vars,
        block_private=block_private,
        require_allowlist=require_allowlist,
    )
    try:
        if raise_for_status:
            if not allow_redirects and resp.status_code in _REDIRECT_STATUSES:
                raise ValueError(f"HTTP redirects are disabled (status {resp.status_code}).")
            resp.raise_for_status()
        declared = _parse_content_length(resp.headers)
        if declared is not None and declared > max_bytes:
            raise ValueError(
                f"Remote response Content-Length ({declared} bytes) exceeds limit ({max_bytes} bytes)."
            )
        buf = bytearray()
        for chunk in resp.iter_content(chunk_size=65536):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Download exceeded total wall-clock timeout ({total_timeout}s).")
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ValueError(f"Remote response exceeded maximum allowed size ({max_bytes} bytes).")
        payload = bytes(buf)
        if return_response_meta:
            return resp.status_code, dict(resp.headers), payload
        return payload
    finally:
        try:
            resp.close()
        except Exception:
            pass
        if owns_session:
            try:
                sess.close()
            except Exception:
                pass


def bounded_download_to_file(
    url: str,
    dest_path,
    *,
    headers: dict | None = None,
    params: dict | None = None,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    total_timeout: float = 300.0,
    max_bytes: int = 512 * 1024 * 1024,
    allow_redirects: bool = False,
    trust_env: bool = False,
    session=None,
    validate_ssrf: bool = False,
    allow_env_vars: tuple[str, ...] = (),
    block_private: bool = True,
    require_allowlist: bool = False,
    chunk_size: int = 65536,
    progress_callback=None,
):
    """Stream HTTP response atomically to disk with timeouts, wall-clock deadline, and size cap."""
    import tempfile
    import time
    from pathlib import Path

    max_bytes = int(max_bytes)
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sess, owns_session, resp, deadline = _bounded_requests_open(
        url,
        method="GET",
        headers=headers,
        params=params,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        total_timeout=total_timeout,
        allow_redirects=allow_redirects,
        trust_env=trust_env,
        session=session,
        validate_ssrf=validate_ssrf,
        allow_env_vars=allow_env_vars,
        block_private=block_private,
        require_allowlist=require_allowlist,
    )
    tmp_path = None
    try:
        if not allow_redirects and resp.status_code in _REDIRECT_STATUSES:
            raise ValueError(f"HTTP redirects are disabled (status {resp.status_code}).")
        resp.raise_for_status()
        declared = _parse_content_length(resp.headers)
        if declared is not None and declared > max_bytes:
            raise ValueError(
                f"Remote file Content-Length ({declared} bytes) exceeds limit ({max_bytes} bytes)."
            )
        total = 0
        with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".dl_", suffix=".tmp", delete=False) as tf:
            tmp_path = Path(tf.name)
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Download exceeded total wall-clock timeout ({total_timeout}s).")
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"Download exceeded maximum allowed size ({max_bytes} bytes).")
                tf.write(chunk)
                if progress_callback is not None:
                    progress_callback(total, declared or 0)
        os.replace(tmp_path, dest)
        tmp_path = None
        return dest
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            resp.close()
        except Exception:
            pass
        if owns_session:
            try:
                sess.close()
            except Exception:
                pass


def _make_no_redirect_opener():
    import urllib.request

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            raise ValueError(f"HTTP redirects are disabled ({code}).")

    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def bounded_urlopen_read(
    url_or_req,
    *,
    timeout: float = 30.0,
    total_timeout: float = 60.0,
    max_bytes: int = 64 * 1024 * 1024,
    opener=None,
    validate_ssrf: bool = False,
    allow_env_vars: tuple[str, ...] = (),
    block_private: bool = True,
) -> bytes:
    """Stdlib-only bounded urllib read with socket timeout, wall-clock deadline, and size cap."""
    import time
    import urllib.request

    raw_url = url_or_req.full_url if hasattr(url_or_req, "full_url") else str(url_or_req)
    if validate_ssrf:
        validate_remote_url(raw_url, allow_env_vars=allow_env_vars, block_private=block_private)
        if opener is None:
            opener = _make_no_redirect_opener()
    else:
        parse_origin(raw_url)
    max_bytes = int(max_bytes)
    deadline = time.monotonic() + max(0.5, float(total_timeout))
    open_fn = opener.open if opener is not None else urllib.request.urlopen
    with open_fn(url_or_req, timeout=min(float(timeout), max(0.5, float(total_timeout)))) as resp:
        declared = _parse_content_length(getattr(resp, "headers", None))
        if declared is not None and declared > max_bytes:
            raise ValueError(f"Remote response Content-Length ({declared} bytes) exceeds limit ({max_bytes} bytes).")
        buf = bytearray()
        read_chunk = getattr(resp, "read1", resp.read)
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Download exceeded total wall-clock timeout ({total_timeout}s).")
            chunk = read_chunk(65536)
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ValueError(f"Remote response exceeded maximum allowed size ({max_bytes} bytes).")
        return bytes(buf)


def bounded_urlopen_to_file(
    url_or_req,
    dest_path,
    *,
    timeout: float = 30.0,
    total_timeout: float = 300.0,
    max_bytes: int = 2 * 1024 * 1024 * 1024,
    validate_ssrf: bool = False,
    allow_env_vars: tuple[str, ...] = (),
    block_private: bool = True,
):
    """Stdlib-only atomic file download via urllib with timeouts, deadline, and size cap."""
    import tempfile
    import time
    import urllib.request
    from pathlib import Path

    raw_url = url_or_req.full_url if hasattr(url_or_req, "full_url") else str(url_or_req)
    opener = None
    if validate_ssrf:
        validate_remote_url(raw_url, allow_env_vars=allow_env_vars, block_private=block_private)
        opener = _make_no_redirect_opener()
    else:
        parse_origin(raw_url)
    max_bytes = int(max_bytes)
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.5, float(total_timeout))
    tmp_path = None
    open_fn = opener.open if opener is not None else urllib.request.urlopen
    try:
        with open_fn(url_or_req, timeout=min(float(timeout), max(0.5, float(total_timeout)))) as resp:
            declared = _parse_content_length(getattr(resp, "headers", None))
            if declared is not None and declared > max_bytes:
                raise ValueError(f"Remote file Content-Length ({declared} bytes) exceeds limit ({max_bytes} bytes).")
            total = 0
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".dl_", suffix=".tmp", delete=False) as tf:
                tmp_path = Path(tf.name)
                read_chunk = getattr(resp, "read1", resp.read)
                while True:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Download exceeded total wall-clock timeout ({total_timeout}s).")
                    chunk = read_chunk(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"Download exceeded maximum allowed size ({max_bytes} bytes).")
                    tf.write(chunk)
        os.replace(tmp_path, dest)
        tmp_path = None
        return dest
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
