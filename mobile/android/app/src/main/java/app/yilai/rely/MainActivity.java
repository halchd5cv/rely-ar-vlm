package app.yilai.rely;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Bundle;
import android.text.InputType;
import android.view.Gravity;
import android.view.ViewGroup;
import android.webkit.PermissionRequest;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;

public final class MainActivity extends Activity {
    private static final int CAMERA_PERMISSION = 1;
    private static final int PICK_PHOTO = 2;
    private Uri service;
    private boolean customService;
    private WebView web;
    private PermissionRequest pendingCamera;
    private ValueCallback<Uri[]> pendingFiles;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        String address;
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(
                getAssets().open("origin.txt"), StandardCharsets.UTF_8))) {
            String line = reader.readLine();
            address = line == null ? "" : line.trim();
        } catch (IOException e) {
            address = "";
        }
        customService = address.isEmpty();
        if (customService) address = getPreferences(MODE_PRIVATE).getString("origin", "");
        service = parseOrigin(address);
        if (service == null) {
            showConnection(address);
        } else {
            openStudio();
        }
    }

    private Uri parseOrigin(String value) {
        try {
            java.net.URI url = new java.net.URI(value.trim());
            if (!"https".equalsIgnoreCase(url.getScheme()) || url.getHost() == null ||
                    url.getRawUserInfo() != null || url.getQuery() != null || url.getFragment() != null ||
                    url.getPort() == 0 || url.getPort() > 65535 || value.trim().endsWith(":") ||
                    !("".equals(url.getRawPath()) || "/".equals(url.getRawPath()))) return null;
            return Uri.parse("https://" + url.getRawAuthority() + "/");
        } catch (java.net.URISyntaxException e) {
            return null;
        }
    }

    private void showConnection(String previousAddress) {
        if (web != null) {
            web.stopLoading();
            if (web.getParent() instanceof ViewGroup) ((ViewGroup) web.getParent()).removeView(web);
            web.destroy();
            web = null;
        }
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        layout.setGravity(Gravity.CENTER_VERTICAL);
        int inset = Math.round(getResources().getDisplayMetrics().density * 28);
        layout.setPadding(inset, inset, inset, inset);
        TextView title = new TextView(this);
        title.setText("连接衣来试衣间");
        title.setTextSize(25);
        TextView description = new TextView(this);
        description.setText(customService ? "请输入你信任的衣来服务 HTTPS 根地址。登录和商品图片会交给这个站点。"
                : "安装包中的地址无效，请联系服务提供方更新安装包。");
        description.setPadding(0, inset / 2, 0, inset / 2);
        layout.addView(title);
        layout.addView(description);
        if (customService) {
            EditText input = new EditText(this);
            input.setSingleLine(true);
            input.setHint("https://");
            input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
            input.setText(previousAddress);
            Button connect = new Button(this);
            connect.setText("连接试衣间");
            connect.setOnClickListener(v -> {
                service = parseOrigin(input.getText().toString());
                if (service == null) {
                    input.setError("请输入有效的 HTTPS 根地址，可包含端口。");
                    return;
                }
                getPreferences(MODE_PRIVATE).edit().putString("origin", service.toString()).apply();
                openStudio();
            });
            layout.addView(input);
            layout.addView(connect);
        }
        setContentView(layout);
    }

    private void openStudio() {
        web = new WebView(this);
        FrameLayout root = new FrameLayout(this);
        root.setFitsSystemWindows(true);
        root.addView(web);
        setContentView(root);
        WebSettings settings = web.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        settings.setMediaPlaybackRequiresUserGesture(false);
        web.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                return !sameOrigin(request.getUrl());
            }

            @Override public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                if (request.isForMainFrame() && !isFinishing()) {
                    AlertDialog.Builder alert = new AlertDialog.Builder(MainActivity.this)
                        .setMessage("暂时连接不上衣来，请检查网络和站点证书。")
                        .setPositiveButton("重试", (dlg, which) -> web.loadUrl(service.toString()))
                        .setNegativeButton("关闭", (dlg, which) -> finish());
                    if (customService) alert.setNeutralButton("更换地址", (dlg, which) -> showConnection(service.toString()));
                    alert.show();
                }
            }
        });
        web.setWebChromeClient(new WebChromeClient() {
            @Override public void onPermissionRequest(PermissionRequest request) {
                if (!sameOrigin(request.getOrigin()) || pendingCamera != null ||
                        !Arrays.asList(request.getResources()).contains(PermissionRequest.RESOURCE_VIDEO_CAPTURE)) {
                    request.deny();
                    return;
                }
                if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                    request.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});
                } else {
                    pendingCamera = request;
                    requestPermissions(new String[]{Manifest.permission.CAMERA}, CAMERA_PERMISSION);
                }
            }

            @Override public void onPermissionRequestCanceled(PermissionRequest request) {
                if (request == pendingCamera) pendingCamera = null;
            }

            @Override public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback, FileChooserParams params) {
                if (pendingFiles != null) pendingFiles.onReceiveValue(null);
                pendingFiles = callback;
                Intent pick = new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                        .setType("image/*").putExtra(Intent.EXTRA_ALLOW_MULTIPLE,
                                params.getMode() == FileChooserParams.MODE_OPEN_MULTIPLE);
                try {
                    startActivityForResult(pick, PICK_PHOTO);
                } catch (ActivityNotFoundException e) {
                    pendingFiles.onReceiveValue(null);
                    pendingFiles = null;
                }
                return true;
            }
        });
        web.loadUrl(service.toString());
    }

    private boolean sameOrigin(Uri uri) {
        if (uri == null || !"https".equals(uri.getScheme()) || uri.getUserInfo() != null) return false;
        int configuredPort = service.getPort() < 0 ? 443 : service.getPort();
        int requestedPort = uri.getPort() < 0 ? 443 : uri.getPort();
        return service.getHost().equalsIgnoreCase(uri.getHost()) && configuredPort == requestedPort;
    }

    @Override public void onRequestPermissionsResult(int code, String[] permissions, int[] grants) {
        super.onRequestPermissionsResult(code, permissions, grants);
        if (code == CAMERA_PERMISSION && pendingCamera != null) {
            if (grants.length > 0 && grants[0] == PackageManager.PERMISSION_GRANTED) {
                pendingCamera.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});
            } else {
                pendingCamera.deny();
            }
            pendingCamera = null;
        }
    }

    @Override protected void onActivityResult(int code, int result, Intent data) {
        super.onActivityResult(code, result, data);
        if (code != PICK_PHOTO || pendingFiles == null) return;
        Uri[] selected = null;
        if (result == RESULT_OK && data != null) {
            if (data.getClipData() != null) {
                selected = new Uri[data.getClipData().getItemCount()];
                for (int i = 0; i < selected.length; i++) selected[i] = data.getClipData().getItemAt(i).getUri();
            } else if (data.getData() != null) {
                selected = new Uri[]{data.getData()};
            }
            if (selected != null) {
                for (Uri uri : selected) {
                    if (uri == null || !"content".equals(uri.getScheme())) { selected = null; break; }
                }
            }
        }
        pendingFiles.onReceiveValue(selected);
        pendingFiles = null;
    }

    @Override protected void onPause() {
        if (web != null) web.onPause();
        super.onPause();
    }

    @Override protected void onResume() {
        super.onResume();
        if (web != null) web.onResume();
    }

    @Override public void onBackPressed() {
        if (web != null && web.canGoBack()) web.goBack();
        else super.onBackPressed();
    }

    @Override protected void onDestroy() {
        if (pendingCamera != null) pendingCamera.deny();
        if (pendingFiles != null) pendingFiles.onReceiveValue(null);
        if (web != null) {
            if (web.getParent() instanceof ViewGroup) ((ViewGroup) web.getParent()).removeView(web);
            web.destroy();
        }
        super.onDestroy();
    }
}
