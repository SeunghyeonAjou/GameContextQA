from __future__ import annotations
import csv, json, os, re, sys
from pathlib import Path
from typing import Any

try:
    import UnityPy
except ImportError:
    print("UnityPy가 없습니다.")
    print("먼저 실행: py -m pip install -U UnityPy")
    sys.exit(1)

GAMES = {
    "Sun Haven": ["Sun Haven"],
    "Doloc Town": ["DolocTown", "Doloc Town"],
}

UNITY_EXTS = {".bundle", ".assets", ".asset", ".resource"}
TEXT_EXTS = {".json", ".csv", ".txt", ".xml", ".po", ".yaml", ".yml"}
KEYWORDS = (
    "local", "lang", "english", "korean", "string", "text",
    "dialog", "quest", "item", "ui", "config", "catalog", "term"
)

def steam_roots():
    roots = []

    if os.name == "nt":
        try:
            import winreg
            for hive, key in [
                (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam"),
            ]:
                try:
                    with winreg.OpenKey(hive, key) as k:
                        for name in ("SteamPath", "InstallPath"):
                            try:
                                roots.append(Path(winreg.QueryValueEx(k, name)[0]))
                            except OSError:
                                pass
                except OSError:
                    pass
        except Exception:
            pass

    roots += [
        Path(r"C:\Program Files (x86)\Steam"),
        Path(r"C:\Program Files\Steam"),
        Path(r"D:\SteamLibrary"),
        Path(r"E:\SteamLibrary"),
        Path(r"F:\SteamLibrary"),
    ]

    out, seen = [], set()
    for root in roots:
        if not root.exists():
            continue

        if str(root).lower() not in seen:
            out.append(root)
            seen.add(str(root).lower())

        vdf = root / "steamapps" / "libraryfolders.vdf"
        if vdf.exists():
            text = vdf.read_text(encoding="utf-8", errors="ignore")
            for p in re.findall(r'"path"\s+"([^"]+)"', text):
                p = Path(p.replace(r"\\", "\\"))
                if p.exists() and str(p).lower() not in seen:
                    out.append(p)
                    seen.add(str(p).lower())
    return out

def find_game(aliases):
    for root in steam_roots():
        common = root / "steamapps" / "common"
        if not common.exists():
            continue
        dirs = {p.name.lower(): p for p in common.iterdir() if p.is_dir()}
        for alias in aliases:
            if alias.lower() in dirs:
                return dirs[alias.lower()]
    return None

def walk_strings(value: Any, path=""):
    if isinstance(value, str):
        s = value.strip()
        if s and len(s) <= 20000:
            yield path, s
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from walk_strings(v, f"{path}.{k}" if path else str(k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from walk_strings(v, f"{path}[{i}]")

def classify(s):
    if re.search(r"<[^>]+>|\{[^}]+\}", s):
        return "markup_or_template"
    if re.fullmatch(r"[A-Za-z0-9_.:/\\-]+", s) and " " not in s:
        return "key_or_identifier"
    if re.search(r"\s", s) and re.search(r"[A-Za-z가-힣ぁ-んァ-ヶ一-龥]", s):
        return "natural_text"
    return "other"

def add(rows, seen, game, source, obj_type, obj_name, field, text):
    text = str(text).strip()
    if not text or len(text) > 20000:
        return
    key = (source, obj_type, obj_name, field, text)
    if key in seen:
        return
    seen.add(key)
    rows.append({
        "game": game,
        "source_file": source,
        "object_type": obj_type,
        "object_name": obj_name,
        "field_path": field,
        "text": text,
        "kind": classify(text),
    })

def candidates(root: Path, full=False):
    found = set()

    for p in root.rglob("*"):
        if not p.is_file():
            continue

        low = str(p).lower().replace("\\", "/")
        name = p.name.lower()
        ext = p.suffix.lower()

        # 이전 실험에서 중요했던 위치
        priority = (
            "/streamingassets/" in low
            or "/aa/" in low
            or "/dtmapi/" in low
            or "/bepinex/plugins/" in low
        )

        if priority and (ext in UNITY_EXTS | TEXT_EXTS or name in {"catalog.json", "settings.json"}):
            found.add(p)
            continue

        # Addressables bundle은 파일명이 hash일 수 있으므로 전부 포함
        if ext == ".bundle" and "/streamingassets/aa/" in low:
            found.add(p)
            continue

        # 대표 Unity serialized asset
        if name in {"resources.assets", "globalgamemanagers", "catalog.json", "settings.json"}:
            found.add(p)
            continue

        if name.startswith("sharedassets") and ".assets" in name:
            found.add(p)
            continue

        # 이름으로 번역 관련 가능성이 높은 파일
        if any(k in name for k in KEYWORDS) and ext in (UNITY_EXTS | TEXT_EXTS):
            found.add(p)
            continue

        if full and ext in UNITY_EXTS:
            found.add(p)

    return sorted(found, key=lambda x: str(x).lower())

def parse_plain(game, root, fp, rows, seen, errors):
    rel = str(fp.relative_to(root))
    try:
        if fp.stat().st_size > 50 * 1024 * 1024:
            return

        ext = fp.suffix.lower()
        if ext == ".json":
            data = json.loads(fp.read_text(encoding="utf-8-sig", errors="replace"))
            for path, text in walk_strings(data):
                add(rows, seen, game, rel, "JSON", fp.name, path, text)

        elif ext == ".csv":
            with fp.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
                for r, row in enumerate(csv.reader(f)):
                    for c, text in enumerate(row):
                        add(rows, seen, game, rel, "CSV", fp.name, f"row[{r}].col[{c}]", text)

        else:
            text = fp.read_text(encoding="utf-8-sig", errors="replace")
            for i, line in enumerate(text.splitlines(), 1):
                add(rows, seen, game, rel, ext.lstrip(".").upper(), fp.name, f"line[{i}]", line)

    except Exception as e:
        errors.append(f"[PLAIN] {rel}: {type(e).__name__}: {e}")

def attach_typetree(env, game_root, cache):
    try:
        from UnityPy.helpers.TypeTreeGenerator import TypeTreeGenerator
    except Exception:
        return False

    try:
        objects = list(env.objects)
        version = next(
            (getattr(getattr(o, "assets_file", None), "unity_version", None)
             for o in objects
             if getattr(getattr(o, "assets_file", None), "unity_version", None)),
            None,
        )
        if not version:
            return False

        key = (str(game_root), version)
        if key not in cache:
            gen = TypeTreeGenerator(version)
            gen.load_local_game(str(game_root))
            cache[key] = gen

        env.typetree_generator = cache[key]
        return True
    except Exception:
        return False

def parse_unity(game, root, fp, rows, seen, errors, tt_cache):
    rel = str(fp.relative_to(root))

    try:
        env = UnityPy.load(str(fp))
        objects = list(env.objects)
    except Exception as e:
        errors.append(f"[LOAD] {rel}: {type(e).__name__}: {e}")
        return

    failed_mono = []

    for obj in objects:
        typ = obj.type.name
        if typ not in {"MonoBehaviour", "TextAsset"}:
            continue

        try:
            obj_name = ""
            try:
                obj_name = obj.peek_name() or ""
            except Exception:
                pass

            if typ == "TextAsset":
                data = obj.parse_as_object()
                obj_name = getattr(data, "m_Name", obj_name) or obj_name
                script = getattr(data, "m_Script", "")
                if isinstance(script, bytes):
                    script = script.decode("utf-8", errors="replace")

                if isinstance(script, str):
                    stripped = script.strip()
                    parsed = None

                    if stripped.startswith(("{", "[")):
                        try:
                            parsed = json.loads(stripped)
                        except Exception:
                            pass

                    if parsed is not None:
                        for path, text in walk_strings(parsed):
                            add(rows, seen, game, rel, typ, obj_name, path, text)
                    else:
                        for i, line in enumerate(script.splitlines(), 1):
                            add(rows, seen, game, rel, typ, obj_name, f"m_Script.line[{i}]", line)

            else:
                try:
                    tree = obj.parse_as_dict()
                except Exception:
                    failed_mono.append(obj)
                    continue

                obj_name = str(tree.get("m_Name", obj_name) or obj_name)
                for path, text in walk_strings(tree):
                    add(rows, seen, game, rel, typ, obj_name, path, text)

        except Exception as e:
            errors.append(f"[OBJ] {rel}/{typ}: {type(e).__name__}: {e}")

    # typetree가 bundle 안에 없을 때 게임 assembly 기반 재시도
    if failed_mono and attach_typetree(env, root, tt_cache):
        for obj in failed_mono:
            try:
                tree = obj.parse_as_dict()
                obj_name = str(tree.get("m_Name", "") or "")
                for path, text in walk_strings(tree):
                    add(rows, seen, game, rel, "MonoBehaviour", obj_name, path, text)
            except Exception as e:
                errors.append(f"[OBJ+TT] {rel}: {type(e).__name__}: {e}")

def write_csv(path, rows):
    fields = [
        "game", "source_file", "object_type", "object_name",
        "field_path", "text", "kind"
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def process_game(game, root, out_root, full=False):
    out = out_root / game.replace(" ", "_")
    out.mkdir(parents=True, exist_ok=True)

    rows, seen, errors = [], set(), []
    tt_cache = {}
    files = candidates(root, full)

    print(f"\n=== {game} ===")
    print(f"설치 경로: {root}")
    print(f"스캔 후보: {len(files)}개")

    inventory = []
    for i, fp in enumerate(files, 1):
        rel = str(fp.relative_to(root))
        print(f"[{i}/{len(files)}] {rel}")

        try:
            size = fp.stat().st_size
        except OSError:
            size = -1

        inventory.append({
            "path": rel,
            "size_bytes": size,
            "suffix": fp.suffix.lower(),
        })

        if fp.suffix.lower() in TEXT_EXTS or fp.name.lower() in {"catalog.json", "settings.json"}:
            parse_plain(game, root, fp, rows, seen, errors)
        else:
            parse_unity(game, root, fp, rows, seen, errors, tt_cache)

    write_csv(out / "strings.csv", rows)
    (out / "strings.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (out / "files.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "size_bytes", "suffix"])
        w.writeheader()
        w.writerows(inventory)

    (out / "errors.log").write_text("\n".join(errors), encoding="utf-8")

    summary = (
        f"Game: {game}\n"
        f"Path: {root}\n"
        f"Scanned candidate files: {len(files)}\n"
        f"Extracted string rows: {len(rows)}\n"
        f"Natural-text rows: {sum(r['kind']=='natural_text' for r in rows)}\n"
        f"Key/identifier rows: {sum(r['kind']=='key_or_identifier' for r in rows)}\n"
        f"Markup/template rows: {sum(r['kind']=='markup_or_template' for r in rows)}\n"
        f"Errors/unsupported objects: {len(errors)}\n"
    )
    (out / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)

    return rows

def main():
    full = "--full" in sys.argv
    out_root = Path.cwd() / "game_text_reextract"
    out_root.mkdir(exist_ok=True)

    game_paths = {}

    for game, aliases in GAMES.items():
        path = find_game(aliases)

        if not path:
            print(f"\n{game} 자동 탐색 실패.")
            raw = input(f"{game} 설치 폴더 직접 입력 (건너뛰기=Enter): ").strip().strip('"')
            if raw and Path(raw).exists():
                path = Path(raw)

        if path:
            game_paths[game] = path

    if not game_paths:
        print("게임을 찾지 못했습니다.")
        return

    combined = []
    for game, path in game_paths.items():
        combined.extend(process_game(game, path, out_root, full))

    write_csv(out_root / "combined_strings.csv", combined)

    print("\n=== 완료 ===")
    print(f"결과 폴더: {out_root}")
    print("게임별 strings.csv / strings.json / files.csv / summary.txt / errors.log 생성")
    print("통합 결과: combined_strings.csv")
    print("\n원하는 번들이 기본 스캔에 빠졌다면:")
    print("  py reextract_games.py --full")

if __name__ == "__main__":
    main()
