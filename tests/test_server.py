import io
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from product_vision import MODEL_DIR, ModelUnavailable, ProductClassifier, Unrecognized, appearance
from server import create_app


def ring():
    image = Image.new("RGBA", (160, 160), "white")
    ImageDraw.Draw(image).ellipse((20, 22, 135, 128), outline="#82704e", width=12)
    return image


def file_tuple(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    buffer.seek(0)
    return buffer, "unrelated-file-name.png"


class ApiTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        self.app = create_app(directory.name, classifier=lambda image: "ring")
        self.client = self.app.test_client()
        self.account = {"email": "one@example.test", "password": "this-is-a-test-password"}

    def test_session_wardrobe_and_private_images(self):
        self.assertEqual(self.client.get("/api/products").status_code, 401)
        self.assertEqual(self.client.get("/api/session").json, {"user": None})
        signup = self.client.post("/api/register", json=self.account)
        self.assertEqual(signup.status_code, 201)
        self.assertIn("HttpOnly", signup.headers["Set-Cookie"])
        self.assertEqual(self.client.get("/api/session").json["user"]["email"], self.account["email"])
        self.assertEqual(self.client.post("/api/register", json=self.account).status_code, 409)
        result = self.client.post("/api/products", data={"image": file_tuple(ring()), "detail": file_tuple(ring())})
        self.assertEqual(result.status_code, 201)
        product = result.json["product"]
        self.assertEqual(product["category"], "ring")
        self.assertEqual(len(product["shape"]["widths"]), 9)
        self.assertTrue(any(c["hole"] for c in product["shape"]["contours"]))
        self.assertEqual(self.client.get("/api/products").json["products"], [product])
        for name in ["texture", "frontTexture", "image"]:
            self.assertEqual(self.client.get(product[name]).mimetype, "image/jpeg")
        other = self.app.test_client()
        other.post("/api/register", json={**self.account, "email": "other@example.test"})
        self.assertEqual(other.get(product["image"]).status_code, 404)
        self.assertEqual(other.get("/api/products").json, {"products": []})
        token = self.client.get_cookie("rely_session").value
        self.assertEqual(self.client.post("/api/logout").status_code, 200)
        self.client.set_cookie("rely_session", token)
        self.assertEqual(self.client.get(product["image"]).status_code, 401)
        self.assertEqual(self.client.post("/api/login", json={**self.account, "password": "wrong-password"}).status_code, 401)
        self.assertEqual(self.client.post("/api/login", json=self.account).status_code, 200)
        self.assertEqual(self.client.get("/api/products").json["products"], [product])

    def test_image_link_endpoint_removed(self):
        self.client.post("/api/register", json=self.account)
        self.assertEqual(self.client.post("/api/image-from-url", json={"url": "https://example.com/item.jpg"}).status_code, 405)
        self.assertEqual(self.client.get("/api/image-from-url").status_code, 404)

    def test_project_manager_endpoint_removed(self):
        self.client.post("/api/register", json=self.account)
        self.assertEqual(self.client.get("/api/manager").status_code, 404)
        self.assertEqual(self.client.put("/api/manager", json={"version": 0, "state": {}}).status_code, 405)

    def test_validation_and_unsupported_upload(self):
        self.assertEqual(self.client.post("/api/register", json={**self.account, "password": "a"}).status_code, 400)
        self.assertEqual(self.client.post("/api/register", json=self.account, headers={"Origin": "https://elsewhere.test"}).status_code, 403)
        self.client.post("/api/register", json=self.account)
        self.assertEqual(self.client.post("/api/products", data={"image": (io.BytesIO(b"bad"), "x.jpg")}).status_code, 400)
        for error, status in [(Unrecognized(), 422), (ModelUnavailable("模型未就绪"), 503)]:
            def classify(_):
                raise error
            client = create_app(self.directory, classifier=classify).test_client()
            client.post("/api/login", json=self.account)
            self.assertEqual(client.post("/api/products", data={"image": file_tuple(ring())}).status_code, status)
        self.assertEqual(self.client.get("/api/products").json["products"], [])


@unittest.skipUnless((MODEL_DIR / "vision_model_quantized.onnx").exists(), "run tools/setup-model.py first")
class ModelTests(unittest.TestCase):
    def test_real_product_pictures_and_unrelated_photo(self):
        from skimage import data
        classify = ProductClassifier(MODEL_DIR)
        for label in ["glasses", "top", "ring"]:
            with self.subTest(label=label), Image.open(ROOT / "web" / "media" / f"{label}.webp") as photo:
                image = photo.convert("RGBA")
                self.assertEqual(classify(image), label)
                self.assertTrue(appearance(image)[0]["shape"]["reliable"])
        with self.assertRaises(Unrecognized):
            classify(Image.fromarray(data.chelsea()).convert("RGBA"))
        with self.assertRaises(Unrecognized):
            classify(Image.new("RGBA", (160, 160), "white"))


if __name__ == "__main__":
    unittest.main()
