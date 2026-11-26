"""衣来 · shared account and wardrobe service for the fitting room."""
import argparse
from contextlib import closing
import hashlib
import io
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import secrets
import socket
import sqlite3
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from flask import Flask, Response, abort, g, jsonify, request
from werkzeug.security import check_password_hash, generate_password_hash

from product_vision import MODEL_DIR, ModelUnavailable, ProductClassifier, Unrecognized, appearance, read_image


ROOT = Path(__file__).resolve().parent
COOKIE = "rely_session"
SESSION_SECONDS = 30 * 24 * 60 * 60
MANAGER_REQUEST_LIMIT = 1024 * 1024
UNRECOGNIZED = "❌未识别成功，换个商品试试吧"


def create_app(data_dir=None, classifier=None):
    app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="")
    app.config["MAX_CONTENT_LENGTH"] = 18 * 1024 * 1024
    directory = Path(data_dir or os.getenv("RELY_DATA_DIR", ROOT / ".rely-data"))
    directory.mkdir(parents=True, exist_ok=True)
    database = directory / "wardrobe.sqlite3"
    with closing(sqlite3.connect(database)) as setup:
        setup.executescript("""
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, password TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY, owner INTEGER NOT NULL REFERENCES users(id), expires INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS products (
                id TEXT PRIMARY KEY, owner INTEGER NOT NULL REFERENCES users(id), created INTEGER NOT NULL,
                descriptor TEXT NOT NULL, thumbnail BLOB NOT NULL, texture BLOB NOT NULL, frontTexture BLOB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS wardrobe ON products(owner, created);
            CREATE TABLE IF NOT EXISTS project_managers (
                owner INTEGER PRIMARY KEY REFERENCES users(id),
                version INTEGER NOT NULL, state TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS login_failures (client TEXT NOT NULL, ts INTEGER NOT NULL);
            CREATE INDEX IF NOT EXISTS login_attempts ON login_failures(client, ts);
        """)
    classify = classifier if classifier is not None else ProductClassifier(MODEL_DIR)

    def db():
        if "connection" not in g:
            g.connection = sqlite3.connect(database, timeout=8)
            g.connection.row_factory = sqlite3.Row
        return g.connection

    @app.teardown_appcontext
    def close(_error):
        if "connection" in g:
            g.connection.close()

    @app.before_request
    def same_origin():
        if request.path == "/api/manager":
            scheme = "https" if os.getenv("RELY_SECURE_COOKIE") == "1" else request.scheme
            origin = request.headers.get("Origin")
            if ((origin is not None and origin != f"{scheme}://{request.host}") or
                    request.headers.get("Sec-Fetch-Site") in {"cross-site", "same-site"}):
                return jsonify(error="请求来源无效。"), 403
        if request.method == "POST" and request.path.startswith("/api/"):
            origin = request.headers.get("Origin")
            if (origin and urlsplit(origin).netloc != request.host) or request.headers.get("Sec-Fetch-Site") == "cross-site":
                return jsonify(error="请求来源无效。"), 403

    @app.after_request
    def private_headers(response):
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "private, no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def token_hash():
        value = request.cookies.get(COOKIE, "")
        return hashlib.sha256(value.encode()).hexdigest()

    def current_user():
        return db().execute(
            "SELECT users.id, email FROM sessions JOIN users ON users.id = sessions.owner WHERE token=? AND expires>?",
            (token_hash(), int(time.time()))).fetchone()

    def require_user():
        user = current_user()
        if user is None:
            abort(401)
        return user

    @app.errorhandler(401)
    def unauthorized(_error):
        return jsonify(error="请先登录账号。"), 401

    @app.errorhandler(413)
    def too_large(_error):
        if request.path == "/api/manager":
            return jsonify(error="项目记录超过 1 MB，请缩短输入后重试。"), 413
        return jsonify(error="图片总大小超过 18 MB，请压缩后重试。"), 413

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/session")
    def get_session():
        user = current_user()
        return jsonify(user={"email": user["email"]} if user else None)

    @app.get("/api/manager")
    def get_manager():
        owner = require_user()["id"]
        row = db().execute("SELECT state, version FROM project_managers WHERE owner=?", (owner,)).fetchone()
        if row is None:
            return jsonify(state=None, version=0)
        return jsonify(state=json.loads(row["state"]), version=row["version"])

    @app.put("/api/manager")
    def save_manager():
        owner = require_user()["id"]
        request.max_content_length = MANAGER_REQUEST_LIMIT
        try:
            body = request.get_json(silent=True)
            if not isinstance(body, dict) or not isinstance(body.get("state"), dict):
                return jsonify(error="项目记录格式无效。"), 400
            version = body.get("version")
            if type(version) is not int or not 0 <= version < 2**53 - 1:
                return jsonify(error="项目版本无效。"), 400
            state = json.dumps(body["state"], ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            if len(state.encode("utf-8")) > MANAGER_REQUEST_LIMIT:
                abort(413)
        except (ValueError, RecursionError):
            return jsonify(error="项目记录格式无效。"), 400

        conn = db()
        with conn:
            if version == 0:
                changed = conn.execute("INSERT INTO project_managers(owner,version,state) VALUES(?,1,?) "
                                       "ON CONFLICT(owner) DO NOTHING", (owner, state))
            else:
                changed = conn.execute("UPDATE project_managers SET version=version+1, state=? "
                                       "WHERE owner=? AND version=?", (state, owner, version))
            if changed.rowcount == 0:
                return jsonify(error="项目已在其他设备上更新，请读取最新版本后再保存。"), 409
        return jsonify(version=version + 1)

    def signed_in(user_id, email):
        token = secrets.token_urlsafe(32)
        timestamp = int(time.time())
        conn = db()
        conn.execute("DELETE FROM sessions WHERE token=? OR expires<=?", (token_hash(), timestamp))
        conn.execute("INSERT INTO sessions VALUES(?,?,?)", (hashlib.sha256(token.encode()).hexdigest(), user_id, timestamp + SESSION_SECONDS))
        conn.commit()
        response = jsonify(user={"email": email})
        response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="Lax",
                            secure=request.is_secure or os.getenv("RELY_SECURE_COOKIE") == "1")
        return response

    @app.post("/api/register")
    @app.post("/api/login")
    def authenticate():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("email"), str) or not isinstance(body.get("password"), str):
            return jsonify(error="请填写邮箱和密码。"), 400
        email, password = body["email"].strip().lower(), body["password"]
        if len(email) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
            return jsonify(error="请输入有效的邮箱地址。"), 400
        if not 8 <= len(password) <= 128:
            return jsonify(error="密码长度需为 8 至 128 位。"), 400
        conn = db()
        if request.path.endswith("/register"):
            try:
                cursor = conn.execute("INSERT INTO users(email,password) VALUES(?,?)", (email, generate_password_hash(password)))
            except sqlite3.IntegrityError:
                return jsonify(error="这个邮箱已注册，请登录。"), 409
            return signed_in(cursor.lastrowid, email), 201
        client = hashlib.sha256(f"{request.remote_addr}:{email}".encode()).hexdigest()
        now = int(time.time())
        conn.execute("DELETE FROM login_failures WHERE ts<?", (now - 900,))
        failures = conn.execute("SELECT COUNT(*) FROM login_failures WHERE client=?", (client,)).fetchone()[0]
        conn.commit()
        if failures >= 10:
            return jsonify(error="尝试次数过多，请稍后再试。"), 429
        user = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if user is None or not check_password_hash(user["password"], password):
            conn.execute("INSERT INTO login_failures VALUES(?,?)", (client, now))
            conn.commit()
            return jsonify(error="邮箱或密码有误。"), 401
        conn.execute("DELETE FROM login_failures WHERE client=?", (client,))
        return signed_in(user["id"], email)

    @app.post("/api/logout")
    def logout():
        db().execute("DELETE FROM sessions WHERE token=?", (token_hash(),))
        db().commit()
        response = jsonify(user=None)
        response.delete_cookie(COOKIE, httponly=True, samesite="Lax")
        return response

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    remote = build_opener(ProxyHandler({}), NoRedirect)

    def public_https(value):
        if not isinstance(value, str) or len(value) > 2048:
            raise ValueError("图片链接无效。")
        parts = urlsplit(value.strip())
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise ValueError("仅支持公开 HTTPS 商品图片链接。")
        try:
            port = parts.port or 443
            addresses = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)
            if not addresses or not all(ipaddress.ip_address(item[4][0]).is_global for item in addresses):
                raise ValueError("图片链接必须指向公开网络地址。")
        except (OSError, UnicodeError) as exc:
            raise ValueError("无法解析商品图片链接。") from exc
        return value.strip()

    def linked_image(url):
        current = public_https(url)
        for _attempt in range(4):
            outgoing = Request(current, headers={"User-Agent": "rely-image-reader/1.0", "Accept": "image/*"})
            try:
                response = remote.open(outgoing, timeout=12)
            except HTTPError as exc:
                if exc.code not in {301, 302, 303, 307, 308} or not exc.headers.get("Location"):
                    raise ValueError("商品图片链接无法读取，请改用上传或粘贴图片。") from exc
                current = public_https(urljoin(current, exc.headers["Location"]))
                exc.close()
                continue
            with response:
                length = response.headers.get("Content-Length")
                if length and (not length.isdigit() or int(length) > 12 * 1024 * 1024):
                    raise ValueError("链接中的图片超过 12 MB，请下载后再上传。")
                data = response.read(12 * 1024 * 1024 + 1)
            if len(data) > 12 * 1024 * 1024:
                raise ValueError("链接中的图片超过 12 MB，请下载后再上传。")
            image = read_image(SimpleNamespace(stream=io.BytesIO(data)))
            output = io.BytesIO()
            image.save(output, format="PNG", optimize=True)
            return output.getvalue()
        raise ValueError("图片链接跳转次数过多，请改用直接图片地址。")

    @app.post("/api/image-from-url")
    def image_from_url():
        require_user()
        body = request.get_json(silent=True)
        try:
            data = linked_image(body.get("url") if isinstance(body, dict) else None)
        except (ValueError, OSError):
            return jsonify(error="商品图片链接无法读取，请确认是公开的直接图片地址，或改用上传、粘贴图片。"), 400
        return Response(data, mimetype="image/png")

    @app.get("/api/products")
    def wardrobe():
        rows = db().execute("SELECT descriptor FROM products WHERE owner=? ORDER BY created DESC, rowid DESC", (require_user()["id"],))
        return jsonify(products=[json.loads(row[0]) for row in rows])

    @app.post("/api/products")
    def upload():
        user = require_user()
        try:
            image = read_image(request.files.get("image"))
            detail_file = request.files.get("detail")
            detail = read_image(detail_file) if detail_file and detail_file.filename else None
            category = classify(image)
            descriptor, images = appearance(image, detail, category)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except Unrecognized:
            return jsonify(error=UNRECOGNIZED), 422
        except ModelUnavailable as exc:
            logging.getLogger(__name__).exception("Product classification unavailable")
            return jsonify(error=str(exc)), 503
        identifier = secrets.token_hex(12)
        now = int(time.time())
        descriptor.update(id=identifier, category=category, createdAt=now,
                          **{name: f"/api/products/{identifier}/{name}" for name in images})
        descriptor["image"] = descriptor["thumbnail"]
        db().execute("INSERT INTO products(id,owner,created,descriptor,thumbnail,texture,frontTexture) VALUES(?,?,?,?,?,?,?)",
                     (identifier, user["id"], now, json.dumps(descriptor), images["thumbnail"], images["texture"], images["frontTexture"]))
        db().commit()
        return jsonify(product=descriptor), 201

    @app.get("/api/products/<identifier>/<asset>")
    def product_asset(identifier, asset):
        user = require_user()
        if asset not in {"thumbnail", "texture", "frontTexture"}:
            abort(404)
        row = db().execute(f"SELECT {asset} FROM products WHERE id=? AND owner=?", (identifier, user["id"])).fetchone()
        if row is None:
            abort(404)
        return Response(row[0], mimetype="image/jpeg")

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--cert", help="HTTPS PEM certificate")
    parser.add_argument("--key", help="HTTPS PEM private key")
    args = parser.parse_args()
    if bool(args.cert) != bool(args.key):
        parser.error("--cert and --key must be supplied together")
    create_app().run(host=args.host, port=args.port, ssl_context=(args.cert, args.key) if args.cert else None)
