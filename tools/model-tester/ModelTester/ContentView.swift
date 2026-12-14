import SwiftUI

struct ContentView: View {
    @StateObject private var viewModel = MLModelViewModel()
    
    var body: some View {
        TabView {
            SingleModelView(viewModel: viewModel)
                .tabItem {
                    Image(systemName: "play.circle")
                    Text("Single Model")
                }
            
            PressureTestView(viewModel: viewModel)
                .tabItem {
                    Image(systemName: "flame")
                    Text("Pressure Test")
                }
            
            CacheModelView(viewModel: viewModel)
                .tabItem {
                    Image(systemName: "externaldrive")
                    Text("Cache Model")
                }
        }
    }
}


#Preview {
    ContentView()
}
