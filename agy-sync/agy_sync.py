#!/usr/bin/env python3
"""agy_sync — 在多台电脑(Linux / Windows / macOS)之间迁移同一个 Antigravity 会话。

纯标准库，Python >= 3.8。把本脚本、agy_sync.json 和 conversations/ 目录放进
一个同步目录（OneDrive / Dropbox / 坚果云 / git 仓库 / U 盘均可），两台电脑各自运行即可。

    python agy_sync.py init  --ws rl="/media/me/Agentic RL"    # 登记本机
    python agy_sync.py list                                      # 列出本机/同步目录中的会话
    python agy_sync.py status                                    # 每个同步会话最新导出来自哪台设备/本机该 import 还是 export
    python agy_sync.py pin <会话ID前缀>                          # 加入同步清单(可多个), unpin 移出
    python agy_sync.py export [ID]                               # 离开前: 本机 -> 同步目录 (不写ID=清单内全部)
    python agy_sync.py import [ID]                               # 到达后: 同步目录 -> 本机 (不写ID=清单内全部)
    python agy_sync.py rules                                     # 生成告诉 Antigravity 路径映射的规则文件
    python agy_sync.py doctor                                    # 检查路径/配置
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote, unquote

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "agy_sync.json"
STORE = HERE / "conversations"

# agy_home 下这些目录不是“会话数据”，永远不同步
EXCLUDE_TOP = {"bin", "builtin", "skills", "daemon", "persistent_terminals",
               "plugin_cli_shims", "knowledge", "playground"}
TEXT_MAX = 64 * 1024 * 1024
# 会话主数据文件: 旧版是 <id>.pb，新版是 SQLite <id>.db (+ WAL 日志 <id>.db-wal)
DATA_SUFFIXES = (".pb", ".db", ".db-wal")
# 运行时临时文件，不同步(拷贝过期的 -shm 共享内存索引反而可能出问题，SQLite 会自动重建)
SKIP_SUFFIXES = (".lock", ".db-shm", ".db-journal")
HISTORY_MAX = 20  # manifest 里保留的导出历史条数
AGY_CANDIDATES = [".gemini/antigravity", ".gemini/antigravity-ide"]
UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
TOKEN_RE = re.compile(r"\{\{AGY:(HOME|AGY_HOME|WS:[^|}]+)\|(uri|uri_vs|native|fwd|json)\}\}")


# ───────────────────────────── 配置 ─────────────────────────────
def this_os() -> str:
    return {"Windows": "windows", "Darwin": "macos"}.get(platform.system(), "linux")


def load_cfg() -> dict:
    if not CONFIG.exists():
        sys.exit(f"找不到 {CONFIG}，请先运行: python agy_sync.py init --ws 别名=工作区路径")
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def save_cfg(cfg: dict) -> None:
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def detect_agy_home() -> str:
    best, best_t = None, -1.0
    for rel in AGY_CANDIDATES:
        d = Path.home() / rel
        cd = d / "conversations"
        pbs = [p for s in DATA_SUFFIXES for p in cd.glob("*" + s)] if cd.is_dir() else []
        t = max((p.stat().st_mtime for p in pbs), default=-1.0)
        if d.is_dir() and (t > best_t or best is None):
            best, best_t = d, t
    return str(best or Path.home() / AGY_CANDIDATES[0])


def current_device(cfg: dict) -> tuple[str, dict]:
    devs = cfg.get("devices", {})
    forced = os.environ.get("AGY_DEVICE")
    if forced:
        if forced not in devs:
            sys.exit(f"AGY_DEVICE={forced} 不在配置里: {list(devs)}")
        return forced, devs[forced]
    host = socket.gethostname().lower()
    for name, d in devs.items():
        if d.get("hostname", "").lower() == host:
            return name, d
    same_os = [(n, d) for n, d in devs.items() if d.get("os") == this_os()]
    if len(same_os) == 1:
        return same_os[0]
    sys.exit("无法判断当前是哪台设备(hostname 未登记且同一 OS 有多台)。"
             "请 `python agy_sync.py init`，或设置环境变量 AGY_DEVICE=<设备名>。")


def roots_of(dev: dict) -> dict[str, str]:
    """token 根名 -> 本机真实路径。"""
    r = {"HOME": dev.get("home") or str(Path.home()), "AGY_HOME": dev["agy_home"]}
    for alias, p in dev.get("workspaces", {}).items():
        r[f"WS:{alias}"] = p
    return r


# ───────────────────────── 路径 <-> token ─────────────────────────
def all_forms(path: str) -> dict[str, str]:
    """同一路径在文本里可能出现的各种写法 -> {form: 字符串}(不去重)。"""
    p = path.rstrip("/\\") or path
    fwd = p.replace("\\", "/")
    native_seps = "\\" in p
    forms = {
        "uri": "file:///" + quote(fwd.lstrip("/"), safe="/:"),
        "uri_vs": "file:///" + quote(re.sub(r"^([A-Za-z]):", lambda m: m.group(1).lower() + ":", fwd.lstrip("/")), safe="/"),
        "native": p,
        "fwd": fwd,
    }
    if native_seps:
        forms["json"] = p.replace("\\", "\\\\")
    return forms


def path_forms(path: str) -> list[tuple[str, str]]:
    """去重后的 [(form, 字符串)]，用于 本机路径 -> token。"""
    out, seen = [], set()
    forms = all_forms(path)
    for k, v in forms.items():
        if v not in seen:
            seen.add(v)
            out.append((k, v))
    return out


def _sep_fix(tail: str, form: str, target_win: bool) -> str:
    if form == "native":
        return re.sub(r"[\\/]", "\\\\" if target_win else "/", tail)
    if form == "json":
        return re.sub(r"\\\\|/", "\\\\\\\\" if target_win else "/", tail)
    return tail


def to_tokens(text: str, dev: dict) -> str:
    """本机真实路径 -> 与设备无关的 {{AGY:root|form}}。"""
    ignore = dev["os"] == "windows"
    table: dict[str, tuple[str, str]] = {}
    for root, path in roots_of(dev).items():
        for form, s in path_forms(path):
            key = s.lower() if ignore else s
            table.setdefault(key, (root, form))
    if not table:
        return text
    pat = re.compile("|".join(re.escape(k) for k in sorted(table, key=len, reverse=True)),
                     re.IGNORECASE if ignore else 0)

    def sub(m: re.Match) -> str:
        root, form = table[m.group(0).lower() if ignore else m.group(0)]
        return "{{AGY:%s|%s}}" % (root, form)

    return pat.sub(sub, text)


def from_tokens(text: str, dev: dict, missing: set, json_ctx: bool = False) -> str:
    """{{AGY:root|form}} -> 本机真实路径(含后续分隔符修正)。"""
    roots = roots_of(dev)
    win = dev["os"] == "windows"
    forms_cache = {r: all_forms(p) for r, p in roots.items()}
    pat = re.compile(TOKEN_RE.pattern + r"""([^\s"'`<>|*?()\[\],;{}]*)""")

    def sub(m: re.Match) -> str:
        root, form, tail = m.group(1), m.group(2), m.group(3)
        if root not in forms_cache:
            missing.add(root)
            return m.group(0)
        f = forms_cache[root]
        base = f.get(form) or f["native"]
        out = base + _sep_fix(tail, form, win)
        # 目标是 .json/.jsonl 文件且原写法不是已转义的 json 形式 -> 反斜杠需转义，否则 JSON 会损坏
        if json_ctx and form != "json":
            out = out.replace("\\", "\\\\")
        return out

    return pat.sub(sub, text)


def is_text(data: bytes) -> bool:
    if b"\x00" in data[:8192]:
        return False
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


# ─────────────── SQLite 会话元数据工作区 URI 重写 ───────────────
def _pb_read_varint(b: bytes, i: int) -> tuple[int, int]:
    val = shift = 0
    while True:
        byte = b[i]
        i += 1
        val |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return val, i
        shift += 7
        if shift > 70:
            raise ValueError("invalid varint")


def _pb_write_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _pb_parse(b: bytes) -> list[tuple[int, int, bytes | int]]:
    fields: list[tuple[int, int, bytes | int]] = []
    i, n = 0, len(b)
    while i < n:
        tag, i = _pb_read_varint(b, i)
        fn, wt = tag >> 3, tag & 7
        if fn == 0:
            raise ValueError("invalid field number 0")
        if wt == 0:
            val, i = _pb_read_varint(b, i)
            fields.append((fn, wt, val))
        elif wt == 1:
            if i + 8 > n:
                raise ValueError("truncated fixed64")
            fields.append((fn, wt, b[i:i + 8]))
            i += 8
        elif wt == 2:
            ln, i = _pb_read_varint(b, i)
            if i + ln > n:
                raise ValueError("truncated bytes")
            fields.append((fn, wt, b[i:i + ln]))
            i += ln
        elif wt == 5:
            if i + 4 > n:
                raise ValueError("truncated fixed32")
            fields.append((fn, wt, b[i:i + 4]))
            i += 4
        else:
            raise ValueError(f"unsupported wire type {wt}")
    return fields


def _pb_encode(fields: list[tuple[int, int, bytes | int]]) -> bytes:
    out = bytearray()
    for fn, wt, val in fields:
        out.extend(_pb_write_varint((fn << 3) | wt))
        if wt == 0:
            out.extend(_pb_write_varint(val))  # type: ignore[arg-type]
        elif wt == 2:
            raw = val  # type: ignore[assignment]
            out.extend(_pb_write_varint(len(raw)))
            out.extend(raw)
        else:
            out.extend(val)  # type: ignore[arg-type]
    return bytes(out)


def _ws_uri(path: str, vscode_colon: bool) -> str:
    p = path.rstrip("/\\") or path
    fwd = re.sub(r"^([A-Za-z]):", lambda m: m.group(1).lower() + ":", p.replace("\\", "/"))
    return "file:///" + quote(fwd.lstrip("/"), safe="/" if vscode_colon else "/:")


def _uri_to_norm_path(uri: str) -> str:
    body = unquote(uri[len("file:///"):]) if uri.startswith("file:///") else unquote(uri)
    if re.match(r"^[A-Za-z]:", body):
        return body[0].lower() + body[1:].rstrip("/")
    return "/" + body.lstrip("/").rstrip("/")


def _map_workspace_uri(
    uri: str, cfg: dict, target_dev: dict, vscode_colon: bool, manifest: dict | None = None
) -> str | None:
    if not uri.startswith("file:///"):
        return None
    norm = _uri_to_norm_path(uri)
    target_ws = target_dev.get("workspaces", {})
    # 匹配任一已登记设备或 manifest 中记录的源设备工作区路径（取最长前缀）
    sources = list(cfg.get("devices", {}).values())
    if manifest and manifest.get("workspaces"):
        sources.append({"os": manifest.get("os"), "workspaces": manifest["workspaces"]})
    best: tuple[int, str, str] | None = None
    for d in sources:
        ignore = d.get("os") == "windows"
        for alias, p in d.get("workspaces", {}).items():
            if alias not in target_ws:
                continue
            cand = _uri_to_norm_path(_ws_uri(p, False))
            a, b = (norm.lower(), cand.lower()) if ignore else (norm, cand)
            if a == b or a.startswith(b + "/"):
                if best is None or len(cand) > best[0]:
                    best = (len(cand), alias, norm[len(cand):])
    if best is None:
        return None
    _, alias, tail = best
    base = _ws_uri(target_ws[alias], vscode_colon)
    return base + quote(tail, safe="/")


def rewrite_db_workspace_uris(
    db_path: Path, cfg: dict, target_dev: dict, manifest: dict | None = None
) -> int:
    """将 SQLite 会话库 trajectory_metadata_blob 中的工作区 URI 改写为本机路径，
    消除迁移后 'This conversation is in a different workspace.' 提示。返回改写字段数。"""
    if not db_path.is_file():
        return 0
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        exists = cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='trajectory_metadata_blob'"
        ).fetchone()
        if not exists:
            return 0
        rows = cur.execute("SELECT id, data FROM trajectory_metadata_blob").fetchall()
        changed_fields = 0
        for row_id, blob in rows:
            if not isinstance(blob, (bytes, bytearray)):
                continue
            top = _pb_parse(bytes(blob))
            new_top = []
            row_changed = False
            for fn, wt, val in top:
                if fn == 1 and wt == 2:
                    sub = _pb_parse(val)  # type: ignore[arg-type]
                    new_sub = []
                    sub_changed = False
                    for sfn, swt, sval in sub:
                        if sfn == 1 and swt == 2:
                            try:
                                u = sval.decode("utf-8")  # type: ignore[union-attr]
                            except UnicodeDecodeError:
                                u = ""
                            mapped = _map_workspace_uri(
                                u, cfg, target_dev, vscode_colon=("%3a" in u.lower()), manifest=manifest
                            )
                            if mapped and mapped != u:
                                new_sub.append((sfn, swt, mapped.encode("utf-8")))
                                sub_changed = True
                                changed_fields += 1
                                continue
                        new_sub.append((sfn, swt, sval))
                    if sub_changed:
                        new_top.append((fn, wt, _pb_encode(new_sub)))
                        row_changed = True
                        continue
                elif fn == 7 and wt == 2:
                    try:
                        u = val.decode("utf-8")  # type: ignore[union-attr]
                    except UnicodeDecodeError:
                        u = ""
                    mapped = _map_workspace_uri(
                        u, cfg, target_dev, vscode_colon=(target_dev.get("os") == "windows"), manifest=manifest
                    )
                    if mapped and mapped != u:
                        new_top.append((fn, wt, mapped.encode("utf-8")))
                        row_changed = True
                        changed_fields += 1
                        continue
                new_top.append((fn, wt, val))
            if row_changed:
                cur.execute(
                    "UPDATE trajectory_metadata_blob SET data = ? WHERE id = ?",
                    (_pb_encode(new_top), row_id),
                )
        if changed_fields:
            con.commit()
            cur.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return changed_fields
    finally:
        con.close()


# ───────────────────────── 会话文件枚举 ─────────────────────────
def agy_home(dev: dict) -> Path:
    return Path(dev["agy_home"]).expanduser()


def entries_for(home: Path, cid: str) -> list[Path]:
    """某会话在 agy_home 下的所有顶层条目: <top>/<id> 或 <top>/<id>.*"""
    out = []
    if not home.is_dir():
        return out
    for top in sorted(home.iterdir()):
        if not top.is_dir() or top.name in EXCLUDE_TOP or top.name.startswith("."):
            continue
        for e in sorted(top.iterdir()):
            if e.name == cid or e.name.startswith(cid + "."):
                out.append(e)
    return out


def skip_file(p: Path) -> bool:
    return p.name.endswith(SKIP_SUFFIXES)


def is_data_file(p: Path) -> bool:
    return p.name.endswith(DATA_SUFFIXES)


def files_of(entry: Path):
    if entry.is_file():
        if not skip_file(entry):
            yield entry
    else:
        for p in sorted(entry.rglob("*")):
            if p.is_file() and not skip_file(p):
                yield p


def local_ids(home: Path) -> list[str]:
    ids = set()
    for sub in ("conversations", "brain"):
        d = home / sub
        if d.is_dir():
            for e in d.iterdir():
                stem = e.name.split(".")[0]
                if UUID_RE.match(stem):
                    ids.add(stem)
    return sorted(ids, key=lambda i: -newest_mtime(home, i))


def newest_mtime(home: Path, cid: str) -> float:
    ts = [f.stat().st_mtime for e in entries_for(home, cid) for f in files_of(e)]
    return max(ts, default=0.0)


def title_of(home: Path, cid: str) -> str:
    t = home / "brain" / cid / ".system_generated" / "logs" / "transcript.jsonl"
    try:
        with t.open(encoding="utf-8") as fh:
            for line in fh:
                j = json.loads(line)
                if j.get("type") == "USER_INPUT":
                    c = re.sub(r"</?USER_REQUEST>", "", j.get("content", "")).strip()
                    return c.replace("\n", " ")[:50]
    except Exception:
        pass
    return "(无标题)"


def fingerprint(home: Path, cid: str) -> str:
    """会话内容指纹: 以 .pb / .db / .db-wal 主数据文件为准(不含被改写的文本文件，避免路径改写造成误报)。
    返回 "" 表示本机没有该会话的主数据文件。"""
    h = hashlib.sha256()
    found = False
    for e in entries_for(home, cid):
        for f in files_of(e):
            if is_data_file(f):
                found = True
                h.update(str(f.relative_to(home)).encode())
                h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest() if found else ""


def app_running() -> bool:
    try:
        if this_os() == "windows":
            out = subprocess.run(["tasklist"], capture_output=True, text=True).stdout.lower()
        else:
            out = subprocess.run(["ps", "-eo", "comm,args"], capture_output=True, text=True).stdout.lower()
        return any(k in out for k in ("antigravity", "language_server"))
    except Exception:
        return False


def pinned(cfg: dict) -> list[str]:
    lst = list(cfg.get("conversations", []))
    if cfg.get("conversation") and cfg["conversation"] not in lst:  # 兼容旧配置
        lst.append(cfg["conversation"])
    return lst


def resolve_ids(sel: str | None, ids: list[str]) -> list[str]:
    """sel=None -> 所有已 pin 的会话；否则按 all/latest/ID前缀。"""
    if sel is None:
        lst = pinned(load_cfg())
        if not lst:
            sys.exit("未指定会话。请先 `python agy_sync.py pin <会话ID>`，或在命令后写会话ID。")
        return lst
    if sel == "all":
        return ids
    if sel == "latest":
        return ids[:1]
    m = [i for i in ids if i.startswith(sel)]
    if not m:
        sys.exit(f"没有匹配 '{sel}' 的会话")
    if len(m) > 1:
        sys.exit(f"'{sel}' 匹配多个会话: {m}")
    return m


# ───────────────────────── 本机同步状态 ─────────────────────────
def state_path(home: Path) -> Path:
    return home / ".agy_sync_state.json"


def load_state(home: Path) -> dict:
    p = state_path(home)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_state(home: Path, st: dict) -> None:
    try:
        state_path(home).write_text(json.dumps(st, indent=2), encoding="utf-8")
    except OSError as e:
        print(f"  ! 无法写入同步状态({e})，冲突检测将失效")


# ───────────────────────── 命令 ─────────────────────────
def cmd_init(a) -> None:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {"devices": {}}
    name = a.name or socket.gethostname()
    old_dev = cfg["devices"].get(name)
    cur_os = this_os()
    cur_host = socket.gethostname()
    cur_home = str(Path.home())
    same_machine = bool(
        old_dev
        and old_dev.get("os") == cur_os
        and old_dev.get("hostname", "").lower() == cur_host.lower()
        and (
            old_dev.get("home", "").lower() == cur_home.lower()
            if cur_os == "windows"
            else old_dev.get("home") == cur_home
        )
    )
    if old_dev and not same_machine:
        print(f"提示: 设备名 '{name}' 原登记于 {old_dev.get('hostname')} ({old_dev.get('home')})，"
              f"现重新绑定到本机 {cur_host} ({cur_home})，已重置旧机路径。")
    dev = dict(old_dev) if same_machine else {}
    prev_agy = dev.get("agy_home") if same_machine else None
    if prev_agy and not Path(prev_agy).expanduser().is_dir():
        prev_agy = None
    dev.update(os=cur_os, hostname=cur_host, home=cur_home,
               agy_home=a.agy_home or prev_agy or detect_agy_home())
    ws = dev.setdefault("workspaces", {})
    for item in a.ws or []:
        alias, _, path = item.partition("=")
        if not path:
            sys.exit("--ws 格式应为 别名=路径，例如 --ws rl=D:\\Agentic RL")
        ws[alias] = path
    cfg["devices"][name] = dev
    save_cfg(cfg)
    print(f"已登记设备 '{name}' ({dev['os']}):")
    print(json.dumps(dev, ensure_ascii=False, indent=2))
    if not Path(dev["agy_home"]).expanduser().is_dir():
        print(f"⚠ 警告: agy_home 目录不存在: {dev['agy_home']}，请确认或用 --agy-home 指定。")
    for alias, p in ws.items():
        if not Path(p).is_dir():
            print(f"⚠ 警告: 工作区 '{alias}' 路径不存在: {p}")
    print("\n在另一台电脑上也运行一次 init，两边的 --ws 别名必须相同(指向各自机器上的同一项目)。")


def cmd_pin(a) -> None:
    cfg = load_cfg()
    name, dev = current_device(cfg)
    home = agy_home(dev)
    lst = pinned(cfg)
    if a.id == "current":
        a.id = os.environ.get("ANTIGRAVITY_CONVERSATION_ID") or sys.exit("没有 ANTIGRAVITY_CONVERSATION_ID，请直接写会话ID")
    if a.id in ("all", "latest"):
        sys.exit("pin 只能指定具体会话")
    cid = resolve_ids(a.id, local_ids(home))[0]
    if cid not in lst:
        lst.append(cid)
    cfg["conversations"] = lst
    cfg.pop("conversation", None)
    save_cfg(cfg)
    print(f"已加入同步清单: {cid}  {title_of(home, cid)}\n当前清单共 {len(lst)} 个: {lst}")


def cmd_unpin(a) -> None:
    cfg = load_cfg()
    lst = pinned(cfg)
    m = [i for i in lst if i.startswith(a.id)]
    if len(m) != 1:
        sys.exit(f"'{a.id}' 在清单中匹配到 {len(m)} 个: {lst}")
    lst.remove(m[0])
    cfg["conversations"] = lst
    cfg.pop("conversation", None)
    save_cfg(cfg)
    print(f"已移出清单: {m[0]}（同步目录里的副本和两台电脑上的会话都不会被删除）")


def cmd_doctor(a) -> None:
    cfg = load_cfg()
    name, dev = current_device(cfg)
    home = agy_home(dev)
    print(f"当前设备     : {name} ({dev['os']})")
    cur_host, cur_home = socket.gethostname(), str(Path.home())
    if dev.get("hostname", "").lower() != cur_host.lower():
        print(f"⚠ hostname 不一致: 配置={dev.get('hostname')} vs 本机={cur_host}")
    if dev.get("home") and (
        dev["home"].lower() != cur_home.lower() if this_os() == "windows" else dev["home"] != cur_home
    ):
        print(f"⚠ 用户主目录不一致: 配置={dev['home']} vs 本机={cur_home}，请重新 init")
    print(f"同步目录     : {HERE}")
    print(f"agy_home     : {home}  {'✓' if home.is_dir() else '✗ 不存在'}")
    for sub in ("conversations", "brain"):
        print(f"  {sub:14}: {'✓' if (home / sub).is_dir() else '✗'}")
    for alias, p in dev.get("workspaces", {}).items():
        print(f"工作区 {alias:8}: {p}  {'✓' if Path(p).is_dir() else '✗ 不存在'}")
    for rel in AGY_CANDIDATES:
        c = Path.home() / rel
        if c.is_dir() and c != home:
            print(f"提示: 还发现 {c}，如果你用的是它，请 init --agy-home 指定")
    others = [n for n in cfg["devices"] if n != name]
    print(f"其他设备     : {others or '(尚未登记)'}")
    print(f"同步清单     : {pinned(cfg) or '(空，用 pin 添加)'}")
    print(f"Antigravity 正在运行: {app_running()}")


def cmd_list(a) -> None:
    cfg = load_cfg()
    name, dev = current_device(cfg)
    home = agy_home(dev)
    st = load_state(home)
    print(f"== 本机 ({name}) {home}")
    for cid in local_ids(home):
        ts = time.strftime("%m-%d %H:%M", time.localtime(newest_mtime(home, cid)))
        flag = "已同步" if st.get(cid, {}).get("sha") == fingerprint(home, cid) else "有未导出改动/未同步"
        print(f"  {cid}  {ts}  [{flag}]  {title_of(home, cid)}")
    print(f"== 同步目录 {STORE}")
    if STORE.is_dir():
        for d in sorted(STORE.iterdir(), key=lambda p: -p.stat().st_mtime):
            mf = d / "manifest.json"
            if mf.exists():
                m = json.loads(mf.read_text(encoding="utf-8"))
                print(f"  {d.name}  {m['exported_at']}  来自 {m['device']}  {m.get('title', '')}")


def sync_state(home: Path, cid: str, m: dict, st: dict) -> str:
    """本机相对同步目录中该会话的状态。"""
    local = fingerprint(home, cid)
    last = st.get(cid, {}).get("sha")
    remote = m.get("sha", "")
    if not local:
        return "本机没有 -> 需 import"
    if local == remote:
        return "一致 ✓"
    if local == last:
        return "同步目录更新 -> 需 import"
    if remote == last:
        return "本机有新进度 -> 需 export"
    return "⚠ 两边都有改动(冲突)"


def cmd_status(a) -> None:
    """每个同步会话: 最新导出来自哪台设备、何时、与本机是否一致、近期导出历史。"""
    cfg = load_cfg()
    name, dev = current_device(cfg)
    home = agy_home(dev)
    st = load_state(home)
    pins = pinned(cfg)
    ids = sorted(d.name for d in STORE.iterdir() if (d / "manifest.json").exists()) if STORE.is_dir() else []
    if a.target:
        ids = resolve_ids(a.target, ids)
    ids += [p for p in pins if p not in ids and not a.target]
    print(f"当前设备: {name} ({dev['os']})\n")
    for cid in ids:
        mf = STORE / cid / "manifest.json"
        pin = "📌" if cid in pins else "  "
        if not mf.exists():
            print(f"{pin} {cid}  同步目录里还没有导出  {title_of(home, cid)}\n")
            continue
        m = json.loads(mf.read_text(encoding="utf-8"))
        me = "(就是本机)" if m["device"] == name else ""
        print(f"{pin} {cid}  {m.get('title', '')}")
        print(f"     最新导出: {m['device']}{me}  {m['exported_at']}")
        print(f"     本机状态: {sync_state(home, cid, m, st)}")
        hist = m.get("history") or []
        if len(hist) > 1:
            print("     导出历史: " + "  ←  ".join(f"{h['device']}@{h['exported_at'][5:16]}" for h in hist[:a.n]))
        print()


def cmd_export(a) -> None:
    cfg = load_cfg()
    name, dev = current_device(cfg)
    home = agy_home(dev)
    if app_running():
        print("⚠ 检测到 Antigravity 仍在运行，建议先让当前会话空闲/关闭窗口再导出，否则 .pb 可能写到一半。")
    st = load_state(home)
    for cid in resolve_ids(a.target, local_ids(home)):
        dest = STORE / cid
        sha = fingerprint(home, cid)
        if not sha:
            print(f"⚠ {cid}: 本机没找到该会话的主数据文件(.pb/.db)，导出的内容可能不完整")
        mf = dest / "manifest.json"
        if mf.exists():
            old = json.loads(mf.read_text(encoding="utf-8"))
            rec = st.get(cid, {})
            last_remote = rec.get("remote_sha") or rec.get("sha")
            if old["sha"] != sha and old["sha"] != last_remote and not a.force:
                print(f"✗ {cid}: 同步目录里的版本({old['device']} 于 {old['exported_at']} 导出)比你上次同步的更新，"
                      f"覆盖会丢失对方的进度。先 import，或加 --force。")
                continue
        tmp = STORE / f".{cid}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        n_text = n_bin = 0
        for e in entries_for(home, cid):
            for f in files_of(e):
                rel = f.relative_to(home)
                out = tmp / "data" / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                raw = f.read_bytes()
                if not is_data_file(f) and len(raw) <= TEXT_MAX and is_text(raw):
                    out.write_text(to_tokens(raw.decode("utf-8"), dev), encoding="utf-8", newline="")
                    n_text += 1
                else:
                    out.write_bytes(raw)
                    n_bin += 1
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        hist = []
        if mf.exists():
            old = json.loads(mf.read_text(encoding="utf-8"))
            hist = old.get("history") or [{k: old.get(k) for k in ("device", "os", "exported_at", "sha")}]
        hist = ([{"device": name, "os": dev["os"], "exported_at": now, "sha": sha}] + hist)[:HISTORY_MAX]
        (tmp / "manifest.json").write_text(json.dumps({
            "id": cid, "device": name, "os": dev["os"], "sha": sha, "title": title_of(home, cid),
            "workspaces": dev.get("workspaces", {}),
            "exported_at": now, "history": hist,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        shutil.rmtree(dest, ignore_errors=True)
        STORE.mkdir(exist_ok=True)
        tmp.rename(dest)
        st[cid] = {"sha": sha, "remote_sha": sha, "at": time.time()}
        print(f"✓ 导出 {cid}  (文本 {n_text} 个已路径标准化, 二进制 {n_bin} 个原样)  {title_of(home, cid)}")
    save_state(home, st)


def cmd_import(a) -> None:
    cfg = load_cfg()
    name, dev = current_device(cfg)
    home = agy_home(dev)
    if not home.is_dir():
        sys.exit(f"✗ 本机 agy_home 不存在: {home}\n"
                 f"  请检查 agy_sync.json 中的设备配置，重新运行 `python agy_sync.py init` 或用 `--agy-home` 指定正确目录。")
    cur_home = Path.home().resolve()
    try:
        home.resolve().relative_to(cur_home)
    except ValueError:
        print(f"⚠ 警告: agy_home ({home}) 不在当前用户目录 ({cur_home}) 下，请确认配置正确。")
    if app_running() and not a.ignore_running:
        sys.exit("✗ Antigravity 正在运行。请完全退出(含 VS Code 里的扩展宿主窗口)后再导入；"
                 "若确认无影响可加 --ignore-running。")
    avail = sorted(d.name for d in STORE.iterdir() if (d / "manifest.json").exists()) if STORE.is_dir() else []
    if a.target == "latest":
        avail = sorted(avail, key=lambda i: -(STORE / i / "manifest.json").stat().st_mtime)
    st = load_state(home)
    done = 0
    for cid in resolve_ids(a.target, avail):
        src = STORE / cid
        m = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
        if m["device"] == name and not a.force:
            print(f"  提示: {cid} 最新一次导出就来自本机({m['exported_at']})，另一台电脑的进度可能还没 export/push")
        local_sha = fingerprint(home, cid)
        rec = st.get(cid, {})
        last_local = rec.get("sha")
        last_remote = rec.get("remote_sha") or last_local
        if local_sha and local_sha != m["sha"] and local_sha != last_local and not a.force:
            print(f"✗ {cid}: 本机版本在上次同步后又有新进度，且与同步目录不同。导入会覆盖本机进度；"
                  f"确认丢弃本机改动请加 --force(会先自动备份)。")
            continue
        if local_sha and (local_sha == m["sha"] or (local_sha == last_local and m["sha"] == last_remote)) and not a.force:
            print(f"= {cid}: 已是最新，跳过")
            continue
        old = entries_for(home, cid)
        if old:
            bk = home / ".agy_sync_backup" / time.strftime("%Y%m%d-%H%M%S") / f"{int(time.time()*1000)%1000:03d}" / cid
            for e in old:
                t = bk / e.relative_to(home)
                t.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(e, t) if e.is_dir() else shutil.copy2(e, t)
            print(f"  已备份本机旧版 -> {bk}")
            for e in old:
                shutil.rmtree(e) if e.is_dir() else e.unlink()
        missing: set = set()
        for f in sorted((src / "data").rglob("*")):
            if not f.is_file() or skip_file(f):
                continue
            out = home / f.relative_to(src / "data")
            out.parent.mkdir(parents=True, exist_ok=True)
            raw = f.read_bytes()
            if not is_data_file(f) and len(raw) <= TEXT_MAX and is_text(raw):
                out.write_text(from_tokens(raw.decode("utf-8"), dev, missing, f.suffix in (".json", ".jsonl")), encoding="utf-8", newline="")
            else:
                out.write_bytes(raw)
        rewritten = 0
        try:
            rewritten = rewrite_db_workspace_uris(home / "conversations" / f"{cid}.db", cfg, dev, manifest=m)
        except Exception as e:
            print(f"  ⚠ 工作区元数据 URI 改写跳过({e})，会话仍可正常使用")
        st[cid] = {"sha": fingerprint(home, cid), "remote_sha": m["sha"], "at": time.time()}
        done += 1
        extra = f"  [已更新工作区 URI ×{rewritten}]" if rewritten else ""
        print(f"✓ 导入 {cid}  来自 {m['device']} ({m['exported_at']}){extra}  {m.get('title', '')}")
        if missing:
            print(f"  ⚠ 本机没有登记这些路径根: {sorted(missing)} —— 请 init --ws 补上后用 --force 重新导入")
    save_state(home, st)
    if done:
        print("\n导入后重启 Antigravity / VS Code。若侧边栏没出现该会话，用“打开文件夹”重新打开对应工作区。")


RULE_TMPL = """---
trigger: always_on
description: 多设备路径映射。会话会在多台电脑之间迁移，历史消息/产物里可能出现“另一台设备”的路径。
---
# 多设备路径映射（自动生成，勿手改；改 agy-sync/agy_sync.json 后运行 `python agy_sync.py rules`）

本会话/项目会在下列设备之间同步。**先根据环境信息里的 OS（或运行 `uname` / `echo %OS%`）判断自己当前在哪台设备**，
之后所有读写文件、运行命令都必须使用**当前设备**的路径。

{tables}

## 规则
1. 历史对话、产物(artifacts)、笔记中若出现**其它设备**的路径，只把它当作同一位置的另一种写法，按上表换算成当前设备路径再访问；不要因为“路径不存在”就判定文件丢失。
2. 新写入文件/文档时，项目内文件优先用**相对工作区根目录的相对路径**，避免再引入绝对路径。
3. 不要把某一台设备的绝对路径硬编码进代码、配置或脚本；确需路径时读环境变量或配置。
4. 命令行方言随 OS 变化：Linux/macOS 用 bash，Windows 用 PowerShell（路径分隔符 `\\`，含空格的路径要加引号）。
5. Antigravity 数据目录（会话 `.pb` 与 brain 产物）见上表 `AGY_HOME`，不要手动编辑 `.pb`；同步请用 `agy_sync.py`。
"""


def cmd_rules(a) -> None:
    cfg = load_cfg()
    name, dev = current_device(cfg)
    blocks = []
    for n, d in cfg["devices"].items():
        rows = ["| 逻辑名 | 路径 |", "|---|---|"]
        for root, p in roots_of(d).items():
            rows.append(f"| `{root}` | `{p}` |")
        blocks.append(f"### 设备 `{n}` — OS: **{d['os']}**\n\n" + "\n".join(rows))
    text = RULE_TMPL.format(tables="\n\n".join(blocks))
    targets = [Path(p) / ".agents" / "rules" / "device-paths.md" for p in dev.get("workspaces", {}).values()]
    if a.global_rule:
        targets.append(Path.home() / ".gemini" / "config" / "rules" / "device-paths.md")
    for t in targets:
        try:
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_text(text, encoding="utf-8")
            print(f"✓ 写入 {t}")
        except OSError as e:
            print(f"✗ 写入失败 {t}: {e}")
    if not targets:
        print("本机未登记任何工作区(init --ws 别名=路径)，未生成规则。")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("init", help="登记本机")
    p.add_argument("--name"); p.add_argument("--agy-home"); p.add_argument("--ws", action="append", metavar="别名=路径")
    p.set_defaults(fn=cmd_init)
    p = sp.add_parser("pin", help="把某个会话加入同步清单(可多次)"); p.add_argument("id"); p.set_defaults(fn=cmd_pin)
    p = sp.add_parser("unpin", help="把会话移出同步清单"); p.add_argument("id"); p.set_defaults(fn=cmd_unpin)
    sp.add_parser("doctor", help="检查").set_defaults(fn=cmd_doctor)
    sp.add_parser("list", help="列出会话").set_defaults(fn=cmd_list)
    p = sp.add_parser("status", help="查看同步会话最新导出来自哪台设备、本机是否需要导入/导出")
    p.add_argument("target", nargs="?"); p.add_argument("-n", type=int, default=5, help="显示几条导出历史")
    p.set_defaults(fn=cmd_status)
    p = sp.add_parser("export", help="本机 -> 同步目录"); p.add_argument("target", nargs="?"); p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_export)
    p = sp.add_parser("import", help="同步目录 -> 本机"); p.add_argument("target", nargs="?"); p.add_argument("--force", action="store_true")
    p.add_argument("--ignore-running", action="store_true")
    p.set_defaults(fn=cmd_import)
    p = sp.add_parser("rules", help="生成路径映射规则文件"); p.add_argument("--global", dest="global_rule", action="store_true")
    p.set_defaults(fn=cmd_rules)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
