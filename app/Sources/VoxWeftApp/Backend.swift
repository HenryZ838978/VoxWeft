import Foundation

/// Starts and stops the local VoxWeft backend via helper scripts in ~/VoxWeft.
/// Start runs off the caller's thread (the Session hops to a background queue);
/// stop is synchronous so applicationWillTerminate can wait for memory to be freed.
enum BackendStatus: Equatable {
    case starting
    case ready
    case error
}

enum BackendError: LocalizedError {
    case scriptMissing(String)
    case failed(Int32, String)
    case timeout

    var errorDescription: String? {
        switch self {
        case .scriptMissing(let path):
            return "找不到脚本：\(path)"
        case .failed(_, let output):
            if let last = output.split(separator: "\n").map(String.init).last(where: { !$0.isEmpty }) {
                return L10n.progress(last)
            }
            return "后端脚本失败"
        case .timeout:
            return "后端启动超时"
        }
    }
}

enum Backend {
    private static var voxDir: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("VoxWeft")
    }

    static var upScript: String { voxDir.appendingPathComponent("voxweft_up.sh").path }
    static var downScript: String { voxDir.appendingPathComponent("voxweft_down.sh").path }

    /// Run `voxweft_up.sh` on a background queue. `progress` and `completion` arrive on the main queue.
    static func start(progress: @escaping (String) -> Void, completion: @escaping (Result<Void, Error>) -> Void) {
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                _ = try runScript(upScript, timeout: 180) { line in
                    DispatchQueue.main.async { progress(line) }
                }
                DispatchQueue.main.async { completion(.success(())) }
            } catch {
                DispatchQueue.main.async { completion(.failure(error)) }
            }
        }
    }

    /// Block until `voxweft_down.sh` finishes, or `timeout` seconds elapse.
    /// Safe to call from applicationWillTerminate on the main thread.
    static func stopSync(timeout: TimeInterval = 10) {
        do {
            _ = try runScript(downScript, timeout: timeout)
        } catch {
            // Best-effort on quit: never throw out of termination.
            NSLog("VoxWeft backend stop failed: %@", error.localizedDescription)
        }
    }

    @discardableResult
    private static func runScript(_ path: String, timeout: TimeInterval, onLine: ((String) -> Void)? = nil) throws -> String {
        guard FileManager.default.fileExists(atPath: path) else {
            throw BackendError.scriptMissing(path)
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/bash")
        proc.arguments = [path]
        proc.currentDirectoryURL = voxDir
        proc.environment = [
            "HOME": FileManager.default.homeDirectoryForCurrentUser.path,
            "USER": NSUserName(),
            "LOGNAME": NSUserName(),
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
            "LANG": "en_US.UTF-8",
            "TMPDIR": NSTemporaryDirectory(),
        ]
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        proc.standardInput = FileHandle.nullDevice

        let collected = NSMutableString()
        let lock = NSLock()

        let handler: (FileHandle) -> Void = { handle in
            let data = handle.availableData
            guard !data.isEmpty, let chunk = String(data: data, encoding: .utf8) else { return }
            lock.lock()
            collected.append(chunk)
            lock.unlock()
            chunk.split(whereSeparator: \.isNewline).forEach { line in
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty { onLine?(trimmed) }
            }
        }
        outPipe.fileHandleForReading.readabilityHandler = handler
        errPipe.fileHandleForReading.readabilityHandler = handler

        try proc.run()

        let deadline = Date().addingTimeInterval(timeout)
        while proc.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.1)
        }

        if proc.isRunning {
            proc.terminate()
            let killBy = Date().addingTimeInterval(2)
            while proc.isRunning && Date() < killBy {
                Thread.sleep(forTimeInterval: 0.05)
            }
            if proc.isRunning {
                kill(proc.processIdentifier, SIGKILL)
                Thread.sleep(forTimeInterval: 0.05)
            }
            outPipe.fileHandleForReading.readabilityHandler = nil
            errPipe.fileHandleForReading.readabilityHandler = nil
            throw BackendError.timeout
        }

        outPipe.fileHandleForReading.readabilityHandler = nil
        errPipe.fileHandleForReading.readabilityHandler = nil
        drain(outPipe.fileHandleForReading, into: collected, lock: lock, onLine: onLine)
        drain(errPipe.fileHandleForReading, into: collected, lock: lock, onLine: onLine)

        lock.lock()
        let output = collected as String
        lock.unlock()

        if proc.terminationStatus != 0 {
            throw BackendError.failed(proc.terminationStatus, output)
        }
        return output
    }

    private static func drain(_ handle: FileHandle, into collected: NSMutableString, lock: NSLock, onLine: ((String) -> Void)?) {
        let data = handle.readDataToEndOfFile()
        guard !data.isEmpty, let chunk = String(data: data, encoding: .utf8) else { return }
        lock.lock()
        collected.append(chunk)
        lock.unlock()
        chunk.split(whereSeparator: \.isNewline).forEach { line in
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { onLine?(trimmed) }
        }
    }
}
