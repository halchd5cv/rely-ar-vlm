import UIKit
import WebKit

@main
final class AppDelegate: UIResponder, UIApplicationDelegate {
    var window: UIWindow?

    func application(_ application: UIApplication,
                     didFinishLaunchingWithOptions options: [UIApplication.LaunchOptionsKey: Any]?) -> Bool {
        let window = UIWindow(frame: UIScreen.main.bounds)
        window.rootViewController = RelyController()
        window.makeKeyAndVisible()
        self.window = window
        return true
    }
}

final class RelyController: UIViewController, WKUIDelegate, WKNavigationDelegate {
    private var service: URL?
    private var webView: WKWebView?
    private var customService = false

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .systemBackground
        let file = Bundle.main.url(forResource: "origin", withExtension: "txt")
        let configured = (file.flatMap { try? String(contentsOf: $0, encoding: .utf8) } ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        customService = configured.isEmpty
        let address = customService ? (UserDefaults.standard.string(forKey: "origin") ?? "") : configured
        guard let url = parseOrigin(address) else {
            showConnection(previousAddress: address)
            return
        }
        openStudio(url: url)
    }

    private func parseOrigin(_ value: String) -> URL? {
        let raw = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let components = URLComponents(string: raw), components.scheme?.lowercased() == "https",
              let host = components.host, !host.isEmpty, components.user == nil, components.password == nil,
              components.query == nil, components.fragment == nil, ["", "/"].contains(components.percentEncodedPath),
              (1...65535).contains(components.port ?? 443), !raw.hasSuffix(":") else { return nil }
        return components.url
    }

    private func showConnection(previousAddress: String) {
        webView?.stopLoading()
        webView?.removeFromSuperview()
        webView = nil
        let title = UILabel()
        title.font = .preferredFont(forTextStyle: .title1)
        title.text = "连接衣来试衣间"
        let detail = UILabel()
        detail.numberOfLines = 0
        detail.text = customService ? "请输入你信任的衣来服务 HTTPS 根地址。登录和商品图片会交给这个站点。"
            : "安装包中的地址无效，请联系服务提供方更新安装包。"
        let stack = UIStackView(arrangedSubviews: [title, detail])
        stack.axis = .vertical
        stack.spacing = 16
        if customService {
            let input = UITextField()
            input.borderStyle = .roundedRect
            input.placeholder = "https://"
            input.accessibilityLabel = "衣来服务地址"
            input.text = previousAddress
            input.keyboardType = .URL
            input.autocapitalizationType = .none
            input.autocorrectionType = .no
            let connect = UIButton(configuration: .filled())
            connect.setTitle("连接试衣间", for: .normal)
            connect.addAction(UIAction { [weak self, weak stack, weak input, weak detail] _ in
                guard let self = self else { return }
                guard let url = self.parseOrigin(input?.text ?? "") else {
                    detail?.text = "请输入有效的 HTTPS 根地址，可包含端口。"
                    return
                }
                UserDefaults.standard.set(url.absoluteString, forKey: "origin")
                stack?.removeFromSuperview()
                self.openStudio(url: url)
            }, for: .touchUpInside)
            stack.addArrangedSubview(input)
            stack.addArrangedSubview(connect)
        }
        stack.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: view.layoutMarginsGuide.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: view.layoutMarginsGuide.trailingAnchor),
            stack.centerYAnchor.constraint(equalTo: view.centerYAnchor)
        ])
    }

    private func openStudio(url: URL) {
        service = url
        let configuration = WKWebViewConfiguration()
        configuration.allowsInlineMediaPlayback = true
        configuration.mediaTypesRequiringUserActionForPlayback = []
        let web = WKWebView(frame: .zero, configuration: configuration)
        web.navigationDelegate = self
        web.uiDelegate = self
        web.allowsBackForwardNavigationGestures = true
        web.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(web)
        NSLayoutConstraint.activate([
            web.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor),
            web.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor),
            web.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            web.trailingAnchor.constraint(equalTo: view.trailingAnchor)
        ])
        webView = web
        web.load(URLRequest(url: url))
    }

    private func sameOrigin(scheme: String?, host: String?, port: Int?) -> Bool {
        guard let service = service, let host = host else { return false }
        return scheme == "https" && host.lowercased() == service.host?.lowercased()
            && (port ?? 443) == (service.port ?? 443)
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        let url = action.request.url
        let trusted = sameOrigin(scheme: url?.scheme, host: url?.host, port: url?.port)
        decisionHandler(trusted ? .allow : .cancel)
    }

    func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin,
                 initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                 decisionHandler: @escaping (WKPermissionDecision) -> Void) {
        let trusted = sameOrigin(scheme: origin.protocol, host: origin.host,
                                 port: origin.port == 0 ? nil : origin.port)
        decisionHandler(trusted && frame.isMainFrame && type == .camera ? .prompt : .deny)
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!,
                 withError error: Error) {
        guard (error as NSError).code != NSURLErrorCancelled,
              let url = service, presentedViewController == nil else { return }
        let alert = UIAlertController(title: "暂时连接不上衣来", message: "请检查网络连接后重试。", preferredStyle: .alert)
        alert.addAction(UIAlertAction(title: "重试", style: .default) { _ in
            webView.load(URLRequest(url: url))
        })
        if customService {
            alert.addAction(UIAlertAction(title: "更换地址", style: .default) { [weak self] _ in
                self?.showConnection(previousAddress: url.absoluteString)
            })
        }
        present(alert, animated: true)
    }
}
