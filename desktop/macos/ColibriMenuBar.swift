import Cocoa
import Foundation

final class ColibriMenuBarApp: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem!
    private var statusMenuItem: NSMenuItem!
    private var toggleMenuItem: NSMenuItem!
    private var loginMenuItem: NSMenuItem!
    private var timer: Timer?
    private var process: Process?
    private var isOnline = false

    private var logWindow: NSPanel?
    private var logTextView: NSTextView?

    private let defaults = UserDefaults.standard
    private var ctxMode: String {
        get { defaults.string(forKey: "colibri_ctx") ?? "16384" }
        set { defaults.set(newValue, forKey: "colibri_ctx") }
    }
    private var policy: String {
        get { defaults.string(forKey: "colibri_policy") ?? "experimental-fast" }
        set { defaults.set(newValue, forKey: "colibri_policy") }
    }
    private var noThink: Bool {
        get { defaults.object(forKey: "colibri_no_think") as? Bool ?? true }
        set { defaults.set(newValue, forKey: "colibri_no_think") }
    }

    private var logFileURL: URL {
        let dir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("colibri-menubar.log")
    }

    private var launchAgentURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/LaunchAgents/io.colibri.menubar.plist")
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        statusItem.button?.title = "🐦"
        let menu = NSMenu()
        statusMenuItem = NSMenuItem(title: "Status: Checking...", action: nil, keyEquivalent: "")
        menu.addItem(statusMenuItem)

        toggleMenuItem = NSMenuItem(title: "Start Colibri", action: #selector(toggleColibri), keyEquivalent: "s")
        menu.addItem(toggleMenuItem)
        menu.addItem(NSMenuItem.separator())

        let ctxMenu = NSMenu()
        for opt in ["Auto", "8192", "16384", "32768"] {
            let item = NSMenuItem(title: opt, action: #selector(selectCtx(_:)), keyEquivalent: "")
            item.representedObject = opt
            item.state = (ctxMode == opt) ? .on : .off
            ctxMenu.addItem(item)
        }
        let ctxItem = NSMenuItem(title: "Context", action: nil, keyEquivalent: "")
        ctxItem.submenu = ctxMenu
        menu.addItem(ctxItem)

        let polMenu = NSMenu()
        for p in ["experimental-fast", "balanced", "quality"] {
            let item = NSMenuItem(title: p, action: #selector(selectPolicy(_:)), keyEquivalent: "")
            item.representedObject = p
            item.state = (policy == p) ? .on : .off
            polMenu.addItem(item)
        }
        let polItem = NSMenuItem(title: "Policy", action: nil, keyEquivalent: "")
        polItem.submenu = polMenu
        menu.addItem(polItem)

        let thinkItem = NSMenuItem(title: "Fast Mode (--no-think)", action: #selector(toggleThink(_:)), keyEquivalent: "")
        thinkItem.state = noThink ? .on : .off
        menu.addItem(thinkItem)

        menu.addItem(NSMenuItem.separator())
        menu.addItem(NSMenuItem(title: "Show Logs...", action: #selector(showLogs), keyEquivalent: "l"))
        menu.addItem(NSMenuItem(title: "Open Web UI (:8791)", action: #selector(openUI), keyEquivalent: "o"))

        loginMenuItem = NSMenuItem(title: "Start at Login", action: #selector(toggleLaunchAtLogin), keyEquivalent: "")
        loginMenuItem.state = FileManager.default.fileExists(atPath: launchAgentURL.path) ? .on : .off
        menu.addItem(loginMenuItem)

        menu.addItem(NSMenuItem.separator())
        menu.addItem(NSMenuItem(title: "Quit", action: #selector(quitApp), keyEquivalent: "q"))
        statusItem.menu = menu

        refreshStatus()
        timer = Timer.scheduledTimer(withTimeInterval: 4.0, repeats: true) { [weak self] _ in
            self?.refreshStatus()
        }
    }

    @objc private func selectCtx(_ sender: NSMenuItem) {
        guard let val = sender.representedObject as? String else { return }
        ctxMode = val
        sender.menu?.items.forEach { $0.state = ($0 == sender) ? .on : .off }
    }

    @objc private func selectPolicy(_ sender: NSMenuItem) {
        guard let val = sender.representedObject as? String else { return }
        policy = val
        sender.menu?.items.forEach { $0.state = ($0 == sender) ? .on : .off }
    }

    @objc private func toggleThink(_ sender: NSMenuItem) {
        noThink.toggle()
        sender.state = noThink ? .on : .off
    }

    @objc private func toggleColibri() {
        isOnline ? stopColibri() : startColibri()
    }

    private func startColibri() {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let coliDir = "\(home)/work/code/colibri/c"
        let modelPath = "\(home)/colibri-models/qwen4-35b-iq3"
        let pythonBin = "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3"
        let execPath = FileManager.default.fileExists(atPath: pythonBin) ? pythonBin : "/usr/bin/env"

        var args = execPath == "/usr/bin/env" ? ["python3", "\(coliDir)/coli"] : ["\(coliDir)/coli"]
        args += ["web", "--model", modelPath, "--ram", "10", "--cap", "2", "--policy", policy, "--host", "127.0.0.1", "--port", "8001", "--no-browser"]
        if ctxMode == "Auto" {
            args.append("--auto-tier")
        } else {
            args += ["--ctx", ctxMode]
        }
        if noThink { args.append("--no-think") }

        FileManager.default.createFile(atPath: logFileURL.path, contents: nil)
        let logHandle = try? FileHandle(forWritingTo: logFileURL)

        let p = Process()
        p.executableURL = URL(fileURLWithPath: execPath)
        p.currentDirectoryURL = URL(fileURLWithPath: coliDir)
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/3.12/bin:/usr/bin:/bin"
        p.environment = env
        p.arguments = args
        p.standardOutput = logHandle
        p.standardError = logHandle
        try? p.run()
        process = p
        refreshStatus()
    }

    private func stopColibri() {
        process?.terminate()
        process = nil
        let kill = Process()
        kill.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
        kill.arguments = ["-f", "coli web"]
        try? kill.run()
        refreshStatus()
    }

    @objc private func showLogs() {
        if logWindow == nil {
            let panel = NSPanel(
                contentRect: NSRect(x: 0, y: 0, width: 640, height: 360),
                styleMask: [.titled, .closable, .resizable],
                backing: .buffered, defer: false
            )
            panel.title = "Colibri Logs"
            panel.center()
            let scroll = NSScrollView(frame: panel.contentView!.bounds)
            scroll.autoresizingMask = [.width, .height]
            scroll.hasVerticalScroller = true
            let tv = NSTextView(frame: scroll.bounds)
            tv.isEditable = false
            tv.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
            scroll.documentView = tv
            panel.contentView?.addSubview(scroll)
            logWindow = panel
            logTextView = tv
        }
        let text = (try? String(contentsOf: logFileURL, encoding: .utf8)) ?? "No logs yet."
        logTextView?.string = String(text.suffix(8000))
        logTextView?.scrollToEndOfDocument(nil)
        logWindow?.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    @objc private func toggleLaunchAtLogin() {
        let fm = FileManager.default
        if fm.fileExists(atPath: launchAgentURL.path) {
            try? fm.removeItem(at: launchAgentURL)
            loginMenuItem.state = .off
        } else {
            let bin = Bundle.main.executablePath ?? ProcessInfo.processInfo.arguments[0]
            let plist = """
            <?xml version="1.0" encoding="UTF-8"?>
            <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
            <plist version="1.0"><dict>
              <key>Label</key><string>io.colibri.menubar</string>
              <key>ProgramArguments</key><array><string>\(bin)</string></array>
              <key>RunAtLoad</key><true/>
            </dict></plist>
            """
            try? fm.createDirectory(at: launchAgentURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? plist.write(to: launchAgentURL, atomically: true, encoding: .utf8)
            loginMenuItem.state = .on
        }
    }

    @objc private func openUI() {
        if let url = URL(string: "http://127.0.0.1:8791") { NSWorkspace.shared.open(url) }
    }

    @objc private func quitApp() { NSApp.terminate(nil) }

    private func refreshStatus() {
        guard let url = URL(string: "http://127.0.0.1:8001/health") else { return }
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.0
        URLSession.shared.dataTask(with: req) { [weak self] _, resp, _ in
            let ok = (resp as? HTTPURLResponse)?.statusCode == 200
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.isOnline = ok
                self.statusItem.button?.title = ok ? "🐦●" : "🐦○"
                self.statusMenuItem.title = ok ? "Status: Online (:8001)" : "Status: Offline"
                self.toggleMenuItem.title = ok ? "Stop Colibri" : "Start Colibri"
            }
        }.resume()
    }
}

let app = NSApplication.shared
let delegate = ColibriMenuBarApp()
app.delegate = delegate
app.setActivationPolicy(.accessory)
app.run()
