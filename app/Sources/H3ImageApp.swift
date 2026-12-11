/* H3 Image — native macOS front end for the h3-image engine.
 * Entry point: points the engine at the bundled shaders, supports the
 * headless --selftest mode (bridge verification for CI/dev), then runs
 * the SwiftUI app. */
import SwiftUI

@main
struct H3ImageApp: App {
    @StateObject private var state = AppState()

    init() {
        /* The shader bundle lives in Contents/Resources; the engine
         * finds it through H3I_SHADERS (see src/app/paths.h). */
        if getenv("H3I_SHADERS") == nil,
           let shaders = Bundle.main.path(forResource: "h3i_shaders",
                                          ofType: "metal") {
            setenv("H3I_SHADERS", shaders, 1)
        }
        if CommandLine.arguments.contains("--selftest") {
            exit(Selftest.run())
        }
    }

    var body: some Scene {
        WindowGroup {
            RootView()
                .environmentObject(state)
                .frame(minWidth: 960, minHeight: 640)
        }
    }
}

struct RootView: View {
    @EnvironmentObject var state: AppState

    var body: some View {
        Group {
            if state.weightsPath != nil {
                MainTabs()
            } else {
                OnboardingView()
            }
        }
        .animation(.default, value: state.weightsPath)
    }
}

struct MainTabs: View {
    @EnvironmentObject var state: AppState

    var body: some View {
        TabView(selection: $state.selectedTab) {
            GenerateView()
                .tabItem { Label(L("tabs.generate"), systemImage: "sparkles") }
                .tag(Tab.generate)
            GalleryView()
                .tabItem { Label(L("tabs.gallery"), systemImage: "photo.on.rectangle.angled") }
                .tag(Tab.gallery)
            SettingsView()
                .tabItem { Label(L("tabs.settings"), systemImage: "gearshape") }
                .tag(Tab.settings)
        }
    }
}