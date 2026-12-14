import SwiftUI

struct PressureTestView: View {
    @ObservedObject var viewModel: MLModelViewModel
    
    var body: some View {
        VStack(spacing: 20) {
            Text("Pressure Test")
                .font(.largeTitle)
                .fontWeight(.bold)
            
            if let error = viewModel.error {
                VStack {
                    Image(systemName: "exclamationmark.triangle")
                        .foregroundColor(.red)
                        .font(.largeTitle)
                    Text("Error: \(error)")
                        .foregroundColor(.red)
                        .multilineTextAlignment(.center)
                }
            }
            
            if !viewModel.statusMessage.isEmpty {
                ScrollView {
                    Text(viewModel.statusMessage)
                        .font(.caption)
                        .foregroundColor(.secondary)
                        .padding(8)
                }
                .frame(maxHeight: 200)
                .background(Color.gray.opacity(0.1))
                .cornerRadius(8)
            }
            
            VStack(spacing: 12) {
                HStack {
                    Text("Models to load: \(viewModel.modelCountToLoad)")
                        .font(.subheadline)
                    Spacer()
                    Stepper("", value: $viewModel.modelCountToLoad, in: 1...30)
                        .labelsHidden()
                }
                
                HStack(spacing: 8) {
                    Button(action: {
                        Task {
                            await viewModel.compileAllModels()
                        }
                    }) {
                        Text("Compile All")
                            .font(.subheadline)
                            .foregroundColor(.white)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(Color.purple)
                            .cornerRadius(8)
                    }
                    
                    Button(action: {
                        Task {
                            await viewModel.loadModelsIntoMemory()
                        }
                    }) {
                        Text("Load Into Memory")
                            .font(.subheadline)
                            .foregroundColor(.white)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(Color.green)
                            .cornerRadius(8)
                    }
                    
                    Button(action: {
                        viewModel.releaseAllModels()
                    }) {
                        Text("Release All")
                            .font(.subheadline)
                            .foregroundColor(.white)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(Color.red)
                            .cornerRadius(8)
                    }
                }
            }
            .padding()
            .background(Color.blue.opacity(0.1))
            .cornerRadius(12)
            
            if viewModel.modelCount > 0 {
                Text("Models loaded: \(viewModel.modelCount)")
                    .font(.subheadline)
                    .foregroundColor(.secondary)
            }
            
            Spacer()
        }
        .padding()
    }
}