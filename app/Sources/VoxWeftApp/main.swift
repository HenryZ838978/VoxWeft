import Foundation

// Force Simplified Chinese for UI and system menus (Quit, Hide, …)
// before AppKit builds the menu bar.
UserDefaults.standard.set(["zh-Hans"], forKey: "AppleLanguages")
VoxWeftApp.main()
