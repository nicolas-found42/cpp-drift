import AppKit

private struct Game: Decodable {
    let id: String
    let name: String
    let launch: String
}

private func loadGames(from hub: URL) throws -> [Game] {
    let prefix = "globalThis.driftGames = "
    let source = try String(contentsOf: hub.appendingPathComponent("games.js"), encoding: .utf8)
        .trimmingCharacters(in: .whitespacesAndNewlines)
    guard source.hasPrefix(prefix), source.hasSuffix(";") else {
        throw CocoaError(.fileReadCorruptFile)
    }
    let json = source.dropFirst(prefix.count).dropLast()
    return try JSONDecoder().decode([Game].self, from: Data(json.utf8))
}

private func gameID(from url: URL) -> String? {
    guard let components = URLComponents(url: url, resolvingAgainstBaseURL: false),
          components.scheme == "cpp-drift-garage", components.host == "play",
          components.user == nil, components.password == nil, components.port == nil,
          components.query == nil, components.fragment == nil,
          components.percentEncodedPath.range(
              of: "^/[a-z0-9]+(-[a-z0-9]+)*$", options: .regularExpression
          ) != nil else {
        return nil
    }
    return String(components.percentEncodedPath.dropFirst())
}

@MainActor
private final class Launcher: NSObject, NSApplicationDelegate {
    private var receivedURL = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        // Setup opens the app once without a URL to register it with Launch Services.
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
            guard self?.receivedURL == false else { return }
            NSApp.terminate(nil)
        }
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        receivedURL = true
        // A cold-start URL can arrive while AppKit is still finishing startup.
        DispatchQueue.main.async {
            for url in urls {
                self.launch(url)
            }
            application.terminate(nil)
        }
    }

    private func launch(_ url: URL) {
        guard let id = gameID(from: url) else { return }
        let hub = Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent()
        let games = hub.deletingLastPathComponent().appendingPathComponent("games")
            .resolvingSymlinksInPath()

        do {
            guard let game = try loadGames(from: hub).first(where: { $0.id == id }) else { return }
            let project = games.appendingPathComponent(id)
            let executable = project.appendingPathComponent(game.launch)
                .standardizedFileURL.resolvingSymlinksInPath()
            guard executable.path.hasPrefix(project.path + "/") else {
                showError("Check the launch path for \(game.name) in hub/games.js.")
                return
            }

            if executable.pathExtension == "app" {
                if NSWorkspace.shared.open(executable) {
                    return
                }
            } else if FileManager.default.isExecutableFile(atPath: executable.path) {
                let process = Process()
                process.executableURL = executable
                process.currentDirectoryURL = project
                try process.run()
                return
            }

            showError("Build \(game.name) first. See games/\(id)/README.md.")
        } catch {
            showError("Check the game's build and catalog entry. \(error.localizedDescription)")
        }
    }

    private func showError(_ detail: String) {
        let alert = NSAlert()
        alert.messageText = "The game could not be opened"
        alert.informativeText = detail
        if #available(macOS 14, *) {
            NSApp.activate()
        } else {
            NSApp.activate(ignoringOtherApps: true)
        }
        alert.runModal()
    }
}

@main
private struct DriftGarage {
    @MainActor
    static func main() {
        let app = NSApplication.shared
        let launcher = Launcher()
        app.delegate = launcher
        withExtendedLifetime(launcher) {
            app.run()
        }
    }
}
